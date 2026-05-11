#!/usr/bin/env python3
"""
Generate a "prosqa-hard" dataset with larger graphs and deeper reasoning chains.

This script implements an enhanced version of the ProsQA graph-construction
algorithm (cf. ProntoQA/ProsQA) to create harder instances by:
- Using larger DAGs (more nodes)
- Favoring deeper parent selections during construction
- Enforcing a minimum reasoning depth from the entity to the correct concept
- Balancing exclusive families before allowing cross links
- Freezing deep exclusive nodes to remain leaf candidates and require long chains
- Requiring multiple branching points along the support path

Output format matches the original ProsQA JSON schema:
[
  {
    "question": str,                 # concatenated facts + final binary question
    "answer": str,                   # "<Entity> is a <Concept A>."
    "steps": [str, ...],             # supporting chain (entity-to-answer path)
    "idx_to_symbol": [str, ...],     # index -> token/name mapping
    "edges": [[int, int], ...],      # directed edges (u -> v)
    "root": int,                     # entity index used in the question
    "target": int,                   # correct concept index for the root entity
    "neg_target": int,               # incorrect concept index for the root entity
  },
  ...
]

By default, outputs are written to data/prosqa_hard as:
- prosqa_hard_train.json
- prosqa_hard_valid.json
- prosqa_hard_test.json

Defaults (hard+):
- graph_nodes=120, min_depth=12
- dataset sizes: train=500000, valid=0, test=1000

Usage (examples):
    # Full-scale with defaults (use with caution: 500k training examples)
    python data_processing/prosqa/make_prosqa_hard.py --out_dir data/prosqa_hard

    # Tiny smoke test (overrides only sizes; keeps conservative-hard graph defaults)
    python data_processing/prosqa/make_prosqa_hard.py --train 3 --valid 0 --test 1

Notes:
- You can later add a "response" field using data_processing/get_prosqa.py with
  --process (optionally --inplace) to keep the format consistent with training scripts.
- Generation is stochastic; set --seed for reproducibility.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple


# ----------------------------- Name generation ----------------------------- #

# A pool of human names for entities (expandable)
ENTITY_NAMES = [
    "Alex", "Bob", "Carol", "Dave", "Eve", "Frank", "Grace", "Heidi",
    "Ivan", "Judy", "Mallory", "Niaj", "Olivia", "Peggy", "Trent",
    "Victor", "Walter", "Sally", "Jack", "Kim", "Liam", "Mia", "Noah",
    "Zoe", "Ryan", "Tina", "Quinn", "Riley", "Avery", "Jordan"
]

# Two-letter syllables to synthesize pseudo-words for concepts.
# 19 consonants x 5 vowels (CV) + 5 vowels x 9 consonants (VC)
# = 95 + 45 = 140 unique 2-letter syllables.
SYLLABLES = [
    # CV (consonant + vowel)
    "ba", "be", "bi", "bo", "bu",
    "ca", "ce", "ci", "co", "cu",
    "da", "de", "di", "do", "du",
    "fa", "fe", "fi", "fo", "fu",
    "ga", "ge", "gi", "go", "gu",
    "ha", "he", "hi", "ho", "hu",
    "ja", "je", "ji", "jo", "ju",
    "ka", "ke", "ki", "ko", "ku",
    "la", "le", "li", "lo", "lu",
    "ma", "me", "mi", "mo", "mu",
    "na", "ne", "ni", "no", "nu",
    "pa", "pe", "pi", "po", "pu",
    "ra", "re", "ri", "ro", "ru",
    "sa", "se", "si", "so", "su",
    "ta", "te", "ti", "to", "tu",
    "va", "ve", "vi", "vo", "vu",
    "wa", "we", "wi", "wo", "wu",
    "ya", "ye", "yi", "yo", "yu",
    "za", "ze", "zi", "zo", "zu",
    # VC (vowel + consonant)
    "ab", "ad", "al", "am", "an", "ap", "ar", "as", "at",
    "eb", "ed", "el", "em", "en", "ep", "er", "es", "et",
    "ib", "id", "il", "im", "in", "ip", "ir", "is", "it",
    "ob", "od", "ol", "om", "on", "op", "or", "os", "ot",
    "ub", "ud", "ul", "um", "un", "up", "ur", "us", "ut",
]


def unique_concept_names(k: int, rng: random.Random) -> List[str]:
    """Generate k unique pseudo-words for concept names.

    Each name is 2-3 syllables plus a playful suffix.
    """
    out: Set[str] = set()
    suffixes = ["pus", "rus", "nus", "bus", "tus", "lus", "mus", "vus"]
    while len(out) < k:
        # n_syl = 2 if rng.random() < 0.6 else 3
        n_syl = 1
        parts = [rng.choice(SYLLABLES) for _ in range(n_syl)]
        # name = ("".join(parts) + rng.choice(suffixes)).lower()
        name = ("".join(parts)).lower()
        out.add(name)
    return list(out)


# ------------------------------ Graph building ----------------------------- #

@dataclass
class NodeInfo:
    label: int  # 0: neither, 1: desc of 0, 2: desc of 1, 3: both
    parents: Set[int]
    children: Set[int]
    depth1: Optional[int]  # depth from node 0 (if in family 1)
    depth2: Optional[int]  # depth from node 1 (if in family 2)


class HardProsQAGenerator:
    def __init__(
        self,
        graph_nodes: int = 200,
        poisson_lambda: float = 1.0,
        depth_bias_alpha: float = 2.0,
        disjoint_prob: float = 0.7,  # split equally across the two families
        min_depth: int = 12,
        cross_family_parent_chance: float = 0.25,
        force_extra_parent_prob: float = 0.20,
        min_branching_on_path: int = 2,
        min_dual_family_nodes: int = 4,
        depth_balance_strength: float = 0.95,
        depth_balance_power: float = 2.0,
        depth_cap_power: float = 2.0,
        per_depth_target_count: int = 8,
        depth_target_family_count: Optional[int] = None,
        rng: Optional[random.Random] = None,
    ) -> None:
        assert graph_nodes >= 3, "graph_nodes must be >= 3"
        assert 0.0 <= cross_family_parent_chance <= 1.0, "cross_family_parent_chance must be in [0, 1]"
        assert 0.0 <= force_extra_parent_prob <= 1.0, "force_extra_parent_prob must be in [0, 1]"
        assert min_branching_on_path >= 0, "min_branching_on_path must be >= 0"
        assert min_dual_family_nodes >= 0, "min_dual_family_nodes must be >= 0"
        self.N = graph_nodes
        self.lam = poisson_lambda
        self.alpha = depth_bias_alpha
        self.p_disjoint = disjoint_prob
        self.min_depth = min_depth
        self.cross_family_parent_chance = cross_family_parent_chance
        self.force_extra_parent_prob = force_extra_parent_prob
        self.min_branching_on_path = min_branching_on_path
        self.min_dual_family_nodes = min_dual_family_nodes
        self.child_penalty_power = 1.1
        self.depth_balance_strength = depth_balance_strength
        self.depth_balance_power = depth_balance_power
        self.depth_balance_min = 0.10
        self.depth_balance_max = 8.0
        self.depth_cap_power = depth_cap_power
        self.per_depth_target_count = max(1, int(per_depth_target_count))
        if depth_target_family_count is None:
            depth_target_family_count = max(1, self.per_depth_target_count // 2)
        self.depth_target_family_count = max(1, int(depth_target_family_count))
        base_fraction = (self.min_dual_family_nodes / max(1, self.N)) * 6.0
        self.max_dual_fraction = min(0.45, max(0.22, base_fraction))
        self.rng = rng or random.Random()

    # ------------------------------ Utilities ------------------------------ #

    def _poisson(self, lam: float) -> int:
        # Knuth's algorithm for Poisson sampling
        L = math.exp(-lam)
        k = 0
        p = 1.0
        while p > L:
            k += 1
            p *= self.rng.random()
        return max(0, k - 1)

    def _depth_to_root_for_sampling(self, node: NodeInfo) -> int:
        # Use the max known family depth; treat None as -1 so +1 becomes 0 weight
        d1 = node.depth1 if node.depth1 is not None else -1
        d2 = node.depth2 if node.depth2 is not None else -1
        return max(d1, d2)

    def _depth_balance_factor(
        self,
        next_depth: int,
        depth_counts: Dict[int, int],
        max_depth: int,
        depth_target: Optional[int] = None,
    ) -> float:
        if self.depth_balance_strength <= 0.0:
            return 1.0
        total = sum(depth_counts.values())
        depth_bins = max(self.min_depth, max_depth) + 1
        avg = total / max(1, depth_bins)
        count_d = depth_counts.get(next_depth, 0)
        ratio = (avg + 1.0) / (count_d + 1.0)
        balance = ratio ** self.depth_balance_power
        if depth_target is not None and count_d >= depth_target:
            overflow = ((depth_target + 1.0) / (count_d + 1.0)) ** self.depth_cap_power
            balance *= overflow
        balance = max(self.depth_balance_min, min(self.depth_balance_max, balance))
        return (1.0 - self.depth_balance_strength) + self.depth_balance_strength * balance

    def build_graph(self) -> Tuple[List[Tuple[int, int]], List[NodeInfo]]:
        """Build a DAG per the enhanced algorithm.

        Returns:
            edges: list of (u, v)
            nodes: list of NodeInfo for indices [0..N-1]
        """
        nodes: List[NodeInfo] = []
        # Initialize node 0 and 1 as the two root families
        nodes.append(NodeInfo(label=1, parents=set(), children=set(), depth1=0, depth2=None))  # idx 0
        nodes.append(NodeInfo(label=2, parents=set(), children=set(), depth1=None, depth2=0))  # idx 1
        edges: List[Tuple[int, int]] = []

        groups: Dict[int, Set[int]] = {0: set(), 1: {0}, 2: {1}, 3: set()}
        family_counts = {1: 1, 2: 1}
        protected: Set[int] = set()
        depth_counts1 = {0: 1}
        depth_counts2 = {0: 1}
        max_depth1 = 0
        max_depth2 = 0
        depth_counts_any = {0: 2}
        max_depth_any = 0

        for idx in range(2, self.N):
            # Decide parent candidate pool based on disjointness constraint
            r = self.rng.random()
            if r <= self.p_disjoint * 0.5:
                candidates = list(groups[0] | groups[1])  # cannot be desc of node 1
            elif r <= self.p_disjoint:
                candidates = list(groups[0] | groups[2])  # cannot be desc of node 0
            else:
                candidates = list(range(idx))  # any existing node

            if not candidates:
                candidates = [0, 1]

            filtered_candidates = [c for c in candidates if c not in protected]
            if filtered_candidates:
                candidates = filtered_candidates

            n_in = self._poisson(self.lam)
            desired_in = n_in
            if len(candidates) >= 2 and self.rng.random() < self.force_extra_parent_prob:
                desired_in = max(desired_in, 2)
            target_in = min(len(candidates), max(1, desired_in))

            # Weights favor deeper nodes
            weights = []
            weights_f1 = []
            weights_f2 = []
            weights_any = []
            for c in candidates:
                depth = self._depth_to_root_for_sampling(nodes[c])
                # depth_bias: (depth + 1)^alpha
                penalty = (1 + len(nodes[c].children)) ** self.child_penalty_power
                w = ((depth + 1) ** self.alpha) / penalty
                weights.append(w)
                w1 = w
                if nodes[c].depth1 is not None:
                    next_d1 = nodes[c].depth1 + 1
                    w1 *= self._depth_balance_factor(next_d1, depth_counts1, max_depth1, self.depth_target_family_count)
                weights_f1.append(w1)
                w2 = w
                if nodes[c].depth2 is not None:
                    next_d2 = nodes[c].depth2 + 1
                    w2 *= self._depth_balance_factor(next_d2, depth_counts2, max_depth2, self.depth_target_family_count)
                weights_f2.append(w2)
                factors = []
                if nodes[c].depth1 is not None:
                    factors.append(self._depth_balance_factor(nodes[c].depth1 + 1, depth_counts1, max_depth1, self.depth_target_family_count))
                if nodes[c].depth2 is not None:
                    factors.append(self._depth_balance_factor(nodes[c].depth2 + 1, depth_counts2, max_depth2, self.depth_target_family_count))
                if nodes[c].depth1 is None and nodes[c].depth2 is None:
                    factors.append(self._depth_balance_factor(0, depth_counts_any, max_depth_any, self.per_depth_target_count))
                else:
                    d_any = max(d for d in (nodes[c].depth1, nodes[c].depth2) if d is not None)
                    factors.append(self._depth_balance_factor(d_any + 1, depth_counts_any, max_depth_any, self.per_depth_target_count))
                if factors:
                    weights_any.append(w * (sum(factors) / len(factors)))
                else:
                    weights_any.append(w)
            total_w = sum(weights)
            probs = [w / total_w for w in weights] if total_w > 0 else [1 / len(candidates)] * len(candidates)

            weight_map = {c: w for c, w in zip(candidates, weights_any)}
            weight_map_f1 = {c: w for c, w in zip(candidates, weights_f1)}
            weight_map_f2 = {c: w for c, w in zip(candidates, weights_f2)}

            current_dual_fraction = len(groups[3]) / max(1, idx)
            allow_cross = current_dual_fraction < self.max_dual_fraction
            min_family_for_cross = max(2, self.min_depth // 2)
            if family_counts[1] < min_family_for_cross or family_counts[2] < min_family_for_cross:
                allow_cross = False
            prefer_family: Optional[int] = None
            if family_counts[1] - family_counts[2] >= 3:
                prefer_family = 2
            elif family_counts[2] - family_counts[1] >= 3:
                prefer_family = 1

            if allow_cross and self.rng.random() < self.cross_family_parent_chance:
                target_mask = 3
            elif prefer_family is not None:
                target_mask = prefer_family
            else:
                target_mask = 1 if self.rng.random() < 0.5 else 2

            def allowed_pool(pool: Sequence[int]) -> List[int]:
                out: List[int] = []
                for c in pool:
                    label = nodes[c].label
                    if label == 0:
                        out.append(c)
                    elif target_mask == 3:
                        out.append(c)
                    elif label == target_mask:
                        out.append(c)
                return out

            def pick_from(pool: Sequence[int], weight_map_local: Dict[int, float]) -> Optional[int]:
                if not pool:
                    return None
                pool_weights = [weight_map_local.get(c, 1.0) for c in pool]
                return self.rng.choices(pool, weights=pool_weights, k=1)[0]

            in_nodes: List[int] = []
            if target_mask & 1:
                preferred = [c for c in candidates if nodes[c].label == 1]
                pick = pick_from(preferred, weight_map_f1) or pick_from([c for c in candidates if nodes[c].label & 1], weight_map_f1)
                if pick is not None:
                    in_nodes.append(pick)
            if target_mask & 2:
                preferred = [c for c in candidates if nodes[c].label == 2 and c not in in_nodes]
                pick = pick_from(preferred, weight_map_f2) or pick_from([c for c in candidates if nodes[c].label & 2 and c not in in_nodes], weight_map_f2)
                if pick is not None:
                    in_nodes.append(pick)

            if not in_nodes:
                base_candidates = allowed_pool(candidates)
                if not base_candidates:
                    if target_mask == 1:
                        base_candidates = [0]
                    elif target_mask == 2:
                        base_candidates = [1]
                    else:
                        base_candidates = list(candidates)
                base_candidates = [c for c in base_candidates if c in weight_map]
                if not base_candidates:
                    base_candidates = list(weight_map.keys())
                if target_mask == 1:
                    base_pick = pick_from(base_candidates, weight_map_f1)
                elif target_mask == 2:
                    base_pick = pick_from(base_candidates, weight_map_f2)
                else:
                    base_pick = pick_from(base_candidates, weight_map)
                if base_pick is not None:
                    in_nodes.append(base_pick)

            # Fill remaining parent slots without duplicates
            while len(in_nodes) < target_in:
                remaining = [c for c in allowed_pool(candidates) if c not in in_nodes]
                if not remaining:
                    break
                if target_mask == 1:
                    rem_weights = [weight_map_f1.get(c, 1.0) for c in remaining]
                elif target_mask == 2:
                    rem_weights = [weight_map_f2.get(c, 1.0) for c in remaining]
                else:
                    rem_weights = [weight_map.get(c, 1.0) for c in remaining]
                extra = self.rng.choices(remaining, weights=rem_weights, k=1)[0]
                in_nodes.append(extra)

            # Deduplicate while preserving order
            seen = set()
            in_nodes = [x for x in in_nodes if not (x in seen or seen.add(x))]

            if in_nodes and all(nodes[u].label == 0 for u in in_nodes):
                fallback_roots = [0, 1]
                self.rng.shuffle(fallback_roots)
                for root in fallback_roots:
                    if root not in in_nodes:
                        in_nodes.append(root)
                        break

            # Final deduplication in case fallbacks added duplicates
            seen.clear()
            in_nodes = [x for x in in_nodes if not (x in seen or seen.add(x))]

            if not in_nodes:
                in_nodes = [0]

            # Determine label via bitwise OR of parent labels
            cur_label = 0
            depth1: Optional[int] = None
            depth2: Optional[int] = None
            for u in in_nodes:
                cur_label |= nodes[u].label
                if nodes[u].depth1 is not None:
                    depth1 = max(depth1 or 0, nodes[u].depth1 + 1)
                if nodes[u].depth2 is not None:
                    depth2 = max(depth2 or 0, nodes[u].depth2 + 1)

            nodes.append(NodeInfo(label=cur_label, parents=set(in_nodes), children=set(), depth1=depth1, depth2=depth2))
            # Update edges and children sets
            for u in in_nodes:
                edges.append((u, idx))
                nodes[u].children.add(idx)

            # Update groups
            groups.setdefault(cur_label, set()).add(idx)
            if cur_label == 1:
                family_counts[1] += 1
            elif cur_label == 2:
                family_counts[2] += 1

            if depth1 is not None and (cur_label & 1):
                depth_counts1[depth1] = depth_counts1.get(depth1, 0) + 1
                if depth1 > max_depth1:
                    max_depth1 = depth1
            if depth2 is not None and (cur_label & 2):
                depth_counts2[depth2] = depth_counts2.get(depth2, 0) + 1
                if depth2 > max_depth2:
                    max_depth2 = depth2
            if depth1 is None and depth2 is None:
                depth_any = 0
            else:
                depth_any = max(d for d in (depth1, depth2) if d is not None)
            depth_counts_any[depth_any] = depth_counts_any.get(depth_any, 0) + 1
            if depth_any > max_depth_any:
                max_depth_any = depth_any

            if nodes[idx].label == 1 and nodes[idx].depth1 is not None and nodes[idx].depth1 >= self.min_depth:
                protected.add(idx)
            if nodes[idx].label == 2 and nodes[idx].depth2 is not None and nodes[idx].depth2 >= self.min_depth:
                protected.add(idx)

            # Also track nodes with no parents as group 0 (entities)
            if n_in == 0:
                groups[0].add(idx)

        return edges, nodes

    # ----------------------------- QA construction ------------------------- #

    def _sent_entity_is_concept(self, ent: str, concept: str) -> str:
        return f"{ent} is a {concept}."

    def _sent_every_is(self, a: str, b: str) -> str:
        return f"Every {a} is a {b}."

    def _compose_facts(self, edges: List[Tuple[int, int]], symbols: List[str], node_infos: List[NodeInfo]) -> List[str]:
        facts: List[str] = []
        indeg = [len(info.parents) for info in node_infos]
        for u, v in edges:
            if indeg[u] == 0:
                facts.append(self._sent_entity_is_concept(symbols[u], symbols[v]))
            else:
                facts.append(self._sent_every_is(symbols[u], symbols[v]))
        # Shuffle facts for less positional bias
        self.rng.shuffle(facts)
        return facts

    def _find_longest_path(self, start: int, goal: int, children: List[Set[int]]) -> Optional[List[int]]:
        """Find a longest path from start to goal in this DAG.

        Since edges are only added from lower to higher indices during construction,
        the natural node index order is a valid topological order.
        """
        import math
        N = len(children)
        # Convert children list to list of lists for speed
        ch = [list(s) for s in children]
        dist = [-math.inf] * N
        prev: List[Optional[int]] = [None] * N
        dist[start] = 0
        # Topological order is 0..N-1
        for u in range(N):
            if dist[u] == -math.inf:
                continue
            for v in ch[u]:
                if dist[u] + 1 > dist[v]:
                    dist[v] = dist[u] + 1
                    prev[v] = u
        if dist[goal] == -math.inf:
            return None
        # Reconstruct path
        path: List[int] = []
        cur: Optional[int] = goal
        while cur is not None:
            path.append(cur)
            cur = prev[cur]
        path.reverse()
        return path

    def _compose_steps_from_path(self, path: List[int], symbols: List[str], indeg: List[int]) -> List[str]:
        steps: List[str] = []
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            if indeg[u] == 0:
                steps.append(self._sent_entity_is_concept(symbols[u], symbols[v]))
            else:
                steps.append(self._sent_every_is(symbols[u], symbols[v]))
        return steps

    def create_problem(self) -> Optional[dict]:
        """Create a single ProsQA-hard instance or return None if constraints fail."""
        edges, nodes = self.build_graph()

        if self.min_dual_family_nodes > 0:
            dual_count = sum(1 for info in nodes if info.label == 3)
            if dual_count < self.min_dual_family_nodes:
                return None

        # Identify candidate concepts (exclusive families) and leaves
        leaves1 = [i for i, info in enumerate(nodes) if info.label == 1 and len(info.children) == 0 and info.depth1 is not None and info.depth1 >= self.min_depth]
        leaves2 = [i for i, info in enumerate(nodes) if info.label == 2 and len(info.children) == 0 and info.depth2 is not None and info.depth2 >= self.min_depth]
        if not leaves1 or not leaves2:
            return None

        def ancestor_count(start: int) -> int:
            seen = set()
            stack = [start]
            while stack:
                cur = stack.pop()
                for parent in nodes[cur].parents:
                    if parent in seen:
                        continue
                    seen.add(parent)
                    stack.append(parent)
            return len(seen)

        size_cache = {}
        for idx in leaves1 + leaves2:
            size_cache[idx] = ancestor_count(idx)

        # Pick leaves with roughly matched depth and descendant size to avoid obvious negatives
        depth_tol = 2
        size_ratio = 2.0
        a_idx = self.rng.choice(leaves1)
        target_depth = nodes[a_idx].depth1 if nodes[a_idx].depth1 is not None else self.min_depth
        target_size = max(1, size_cache.get(a_idx, 1))
        candidates_b = [
            j for j in leaves2
            if nodes[j].depth2 is not None
            and abs(nodes[j].depth2 - target_depth) <= depth_tol
            and (target_size / size_ratio) <= max(1, size_cache.get(j, 1)) <= (target_size * size_ratio)
        ]
        b_idx = self.rng.choice(candidates_b) if candidates_b else self.rng.choice(leaves2)
        root_idx = 0 if self.rng.random() < 0.5 else 1
        target_idx = a_idx if root_idx == 0 else b_idx
        neg_target_idx = b_idx if root_idx == 0 else a_idx

        # Prepare symbol map: assign names
        indeg = [len(info.parents) for info in nodes]
        # Count how many entities (indegree 0); ensure at least 2 names available
        ent_indices = [i for i, d in enumerate(indeg) if d == 0]
        # Assign human names to entities; node 0 and 1 must have names
        entity_names = self.rng.sample(ENTITY_NAMES, k=min(len(ent_indices), len(ENTITY_NAMES)))
        ent_name_map: Dict[int, str] = {}
        # Guarantee names for 0 and 1 first
        if len(entity_names) < 2:
            # Fill if needed
            extra = ENTITY_NAMES + [f"Entity{i}" for i in range(100)]
            entity_names = self.rng.sample(extra, k=2)
        ent_name_map[0] = entity_names[0]
        ent_name_map[1] = entity_names[1]
        # Other entities get remaining names (if any)
        remaining_names = [n for n in entity_names if n not in (ent_name_map[0], ent_name_map[1])]
        for idx in ent_indices:
            if idx in ent_name_map:
                continue
            if remaining_names:
                ent_name_map[idx] = remaining_names.pop()
            else:
                ent_name_map[idx] = f"Entity{idx}"

        # Concept names for nodes with parents
        num_concepts = sum(1 for d in indeg if d > 0)
        concept_names = unique_concept_names(num_concepts, self.rng)
        concept_iter = iter(concept_names)
        concept_name_map: Dict[int, str] = {}
        for i, d in enumerate(indeg):
            if d > 0:
                concept_name_map[i] = next(concept_iter)

        # Build idx_to_symbol list
        idx_to_symbol: List[str] = []
        for i in range(len(nodes)):
            if i in ent_name_map:
                idx_to_symbol.append(ent_name_map[i])
            else:
                idx_to_symbol.append(concept_name_map[i])

        # Compose facts
        facts = self._compose_facts(edges, idx_to_symbol, nodes)

        # Compose steps using a LONGEST path from entity node 0 to concept A
        path = self._find_longest_path(root_idx, target_idx, [n.children for n in nodes])
        if not path:
            return None

        if self.min_branching_on_path > 0:
            branching_count = sum(1 for node_idx in path[:-1] if len(nodes[node_idx].children) >= 2)
            if branching_count < self.min_branching_on_path:
                return None
        steps = self._compose_steps_from_path(path, idx_to_symbol, indeg)

        entity_name = idx_to_symbol[root_idx]
        concept_target = idx_to_symbol[target_idx]
        concept_neg = idx_to_symbol[neg_target_idx]
        if self.rng.random() < 0.5:
            concept_first, concept_second = concept_target, concept_neg
        else:
            concept_first, concept_second = concept_neg, concept_target

        # Build the long question string (facts concatenated + final question)
        question = " ".join(facts + [f"Is {entity_name} a {concept_first} or {concept_second}?"])
        answer = f"{entity_name} is a {concept_target}."

        ex = {
            "question": question,
            "answer": answer,
            "steps": steps,
            "idx_to_symbol": idx_to_symbol,
            "edges": [[int(u), int(v)] for (u, v) in edges],
            "root": int(root_idx),
            "target": int(target_idx),
            "neg_target": int(neg_target_idx),
        }
        return ex


# --------------------------------- CLI ------------------------------------- #

class ProgressBar:
    def __init__(self, total: int, desc: str = "", width: int = 30) -> None:
        self.total = max(0, int(total))
        self.desc = desc
        self.width = width
        self.n = 0
        self.start = time.time()
        self.last_print = 0.0
        self.is_tty = sys.stdout.isatty()
        if self.total == 0:
            return
        self._print(force=True)

    def update(self, inc: int = 1) -> None:
        if self.total == 0:
            return
        self.n = min(self.total, self.n + inc)
        # throttle refresh to ~5Hz
        now = time.time()
        if (now - self.last_print) >= 0.2 or self.n == self.total:
            self._print()

    def _format_bar(self) -> str:
        if self.total == 0:
            return ""
        frac = self.n / self.total if self.total else 1.0
        filled = int(self.width * frac)
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = max(1e-6, time.time() - self.start)
        rate = self.n / elapsed
        pct = int(frac * 100)
        return f"{self.desc} [{bar}] {pct:3d}% ({self.n}/{self.total}) {rate:5.1f}/s"

    def _print(self, force: bool = False) -> None:
        msg = self._format_bar()
        self.last_print = time.time()
        if self.is_tty:
            sys.stdout.write("\r" + msg)
            sys.stdout.flush()
            if self.n == self.total:
                sys.stdout.write("\n")
        else:
            # Non-TTY: print occasionally to avoid log spam
            if force or self.n == self.total or (self.total > 0 and self.n % max(1, self.total // 10) == 0):
                print(msg)

    def close(self) -> None:
        if self.total == 0:
            return
        if self.n < self.total:
            self.n = self.total
            self._print(force=True)

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out_dir", type=Path, default=Path("data/prosqa_hard"), help="Output directory for JSON files")
    p.add_argument("--train", type=int, default=500000, help="Number of training examples (default: 500000)")
    p.add_argument("--valid", type=int, default=0, help="Number of validation examples (default: 0)")
    p.add_argument("--test", type=int, default=1000, help="Number of test examples (default: 1000)")

    # Graph hardness parameters
    p.add_argument("--graph_nodes", type=int, default=60, help="Number of nodes in each graph (default: 60)")
    p.add_argument("--min_depth", type=int, default=8, help="Minimum depth from entity to correct concept (default: 8)")
    p.add_argument("--max_tries", type=int, default=18, help="Max attempts per example to meet constraints")
    p.add_argument("--seed", type=int, default=42, help="Random seed")

    # Optional output fields. `question`, `answer`, `steps` are always written;
    # everything else below is toggleable.
    p.add_argument(
        "--include_idx_to_symbol",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include the idx_to_symbol mapping in each example.",
    )
    p.add_argument(
        "--include_edges",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include the edges list in each example.",
    )
    p.add_argument(
        "--include_root",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include the root node index in each example.",
    )
    p.add_argument(
        "--include_target",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include the target node index in each example.",
    )
    p.add_argument(
        "--include_neg_target",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include the neg_target node index in each example.",
    )
    p.add_argument(
        "--include_response",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include a 'response' field (steps + '### answer') in each example.",
    )

    args = p.parse_args()

    required_fields = {"question", "answer", "steps"}
    optional_field_toggles = {
        "idx_to_symbol": args.include_idx_to_symbol,
        "edges": args.include_edges,
        "root": args.include_root,
        "target": args.include_target,
        "neg_target": args.include_neg_target,
    }
    rng = random.Random(args.seed)

    # Fixed generation defaults to keep only two user-facing knobs.
    gen_defaults = dict(
        poisson_lambda=0.8,
        depth_bias_alpha=1.0,
        disjoint_prob=0.45,
        cross_family_parent_chance=0.20,
        force_extra_parent_prob=0.10,
        min_branching_on_path=1,
        min_dual_family_nodes=2,
        depth_balance_strength=0.95,
        depth_balance_power=2.0,
        depth_cap_power=2.0,
        per_depth_target_count=6,
        depth_target_family_count=4,
    )

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    def gen_split(n: int, split_name: str) -> List[dict]:
        data: List[dict] = []
        pb = ProgressBar(n, desc=f"[{split_name}] generating") if n > 0 else None
        for i in range(n):
            # Try multiple times to build a satisfying instance
            ex: Optional[dict] = None
            for _ in range(args.max_tries):
                gen = HardProsQAGenerator(
                    graph_nodes=args.graph_nodes,
                    poisson_lambda=gen_defaults["poisson_lambda"],
                    depth_bias_alpha=gen_defaults["depth_bias_alpha"],
                    disjoint_prob=gen_defaults["disjoint_prob"],
                    min_depth=args.min_depth,
                    cross_family_parent_chance=gen_defaults["cross_family_parent_chance"],
                    force_extra_parent_prob=gen_defaults["force_extra_parent_prob"],
                    min_branching_on_path=gen_defaults["min_branching_on_path"],
                    min_dual_family_nodes=gen_defaults["min_dual_family_nodes"],
                    depth_balance_strength=gen_defaults["depth_balance_strength"],
                    depth_balance_power=gen_defaults["depth_balance_power"],
                    depth_cap_power=gen_defaults["depth_cap_power"],
                    per_depth_target_count=gen_defaults["per_depth_target_count"],
                    depth_target_family_count=gen_defaults["depth_target_family_count"],
                    rng=rng,
                )
                ex = gen.create_problem()
                if ex is not None:
                    break
            if ex is None:
                # Relax depth slightly as a fallback
                for md in range(max(2, args.min_depth - 1), 1, -1):
                    gen = HardProsQAGenerator(
                        graph_nodes=args.graph_nodes,
                        poisson_lambda=gen_defaults["poisson_lambda"],
                        depth_bias_alpha=gen_defaults["depth_bias_alpha"],
                        disjoint_prob=gen_defaults["disjoint_prob"],
                        min_depth=md,
                        cross_family_parent_chance=min(1.0, gen_defaults["cross_family_parent_chance"] * 0.9),
                        force_extra_parent_prob=gen_defaults["force_extra_parent_prob"],
                        min_branching_on_path=min(gen_defaults["min_branching_on_path"], max(0, (md // 2))),
                        min_dual_family_nodes=max(0, gen_defaults["min_dual_family_nodes"] - 1),
                        depth_balance_strength=gen_defaults["depth_balance_strength"],
                        depth_balance_power=gen_defaults["depth_balance_power"],
                        depth_cap_power=gen_defaults["depth_cap_power"],
                        per_depth_target_count=gen_defaults["per_depth_target_count"],
                        depth_target_family_count=gen_defaults["depth_target_family_count"],
                        rng=rng,
                    )
                    ex = gen.create_problem()
                    if ex is not None:
                        break
            if ex is None:
                # Last resort: shrink graph a bit and try again
                gen = HardProsQAGenerator(
                    graph_nodes=max(50, args.graph_nodes // 2),
                    poisson_lambda=gen_defaults["poisson_lambda"],
                    depth_bias_alpha=gen_defaults["depth_bias_alpha"],
                    disjoint_prob=gen_defaults["disjoint_prob"],
                    min_depth=max(4, args.min_depth // 2),
                    cross_family_parent_chance=min(1.0, gen_defaults["cross_family_parent_chance"] * 0.6),
                    force_extra_parent_prob=gen_defaults["force_extra_parent_prob"],
                    min_branching_on_path=max(0, gen_defaults["min_branching_on_path"] // 2),
                    min_dual_family_nodes=max(0, gen_defaults["min_dual_family_nodes"] // 2),
                    depth_balance_strength=gen_defaults["depth_balance_strength"],
                    depth_balance_power=gen_defaults["depth_balance_power"],
                    depth_cap_power=gen_defaults["depth_cap_power"],
                    per_depth_target_count=gen_defaults["per_depth_target_count"],
                    depth_target_family_count=gen_defaults["depth_target_family_count"],
                    rng=rng,
                )
                ex = gen.create_problem()

            if ex is None:
                print(f"[warn] Failed to create example {i+1}/{n} for split '{split_name}' after retries; skipping.")
                if pb:
                    pb.update(1)
                continue

            for field_name, enabled in optional_field_toggles.items():
                if not enabled:
                    ex.pop(field_name, None)

            if args.include_response:
                steps = ex.get("steps", []) or []
                answer = ex.get("answer", "").strip()
                response_parts = []
                if steps:
                    response_parts.append("\n".join(steps))
                if answer:
                    response_parts.append(f"### {answer}")
                ex["response"] = "\n".join([p for p in response_parts if p])

            missing_required = required_fields - ex.keys()
            assert not missing_required, (
                f"Generated example is missing required fields: {sorted(missing_required)}"
            )

            data.append(ex)
            if pb:
                pb.update(1)
        if pb:
            pb.close()
        return data

    splits = {
        "train": args.train,
        "valid": args.valid,
        "test": args.test,
    }

    all_ok = True
    for split, count in splits.items():
        print(f"Generating split '{split}' with {count} examples...")
        data = gen_split(count, split)
        out_path = out_dir / f"graph_simple_min_depth{args.min_depth}_per_depth_target{gen_defaults['per_depth_target_count']}_nodes{args.graph_nodes}_{split}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"[saved] {out_path} ({len(data)} examples)")
        if len(data) < count:
            all_ok = False

    print("Done.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
