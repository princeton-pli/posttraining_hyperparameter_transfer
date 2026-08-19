"""WikiSQL text-to-SQL task (Salesforce/wikisql).

Prompt: the table context (title + typed columns) and the natural-language
question, rendered with a trailing `SQL:` marker the model completes:

    Table: 1962 VFL season
    Columns: Home team (text), Home team score (real), ...
    Question: What was the home team's score at Junction Oval?
    SQL:

Target: the dataset's canonical human-readable query (``sql.human_readable``),
e.g. `SELECT Home team score FROM table WHERE Venue = Junction Oval`.

Scoring: exact match on normalized SQL strings (case-folded, whitespace
collapsed, trailing ';' stripped) — i.e. logical-form string accuracy, no DB
execution.

The expected schema is the official Salesforce/wikisql one (question / table /
sql.human_readable). The hub repo is script-based and cannot be loaded with
datasets>=3; materialize it locally with scripts/prepare_wikisql.py and point
dataset_path / eval_dataset_path at the saved splits.
"""

import re
from typing import Optional

from eval_math import _clean_special_tokens

from components.tasks import Task


class WikiSQLTask(Task):

    name = "wikisql"
    answer_style = "sql"

    def build_prompt(self, example: dict) -> str:
        table = example["table"]
        title = (table.get("caption") or table.get("section_title")
                 or table.get("page_title") or "").strip()
        columns = ", ".join(
            f"{header} ({col_type})"
            for header, col_type in zip(table["header"], table["types"])
        )
        lines = []
        if title:
            lines.append(f"Table: {title}")
        lines.append(f"Columns: {columns}")
        lines.append(f"Question: {example['question']}")
        return "\n".join(lines)

    def render_prompt(self, prompt: str) -> str:
        return f"{prompt}\nSQL:"

    def build_target(self, example: dict) -> str:
        return example["sql"]["human_readable"]

    def gold_answer(self, example: dict) -> Optional[str]:
        return example["sql"]["human_readable"]

    def extract_answer(self, text: str) -> Optional[str]:
        """Take the first non-empty generated line as the predicted query."""
        text = _clean_special_tokens(text)
        for line in text.splitlines():
            line = line.strip()
            if line:
                return line
        return None

    def normalize_answer(self, s: Optional[str]) -> Optional[str]:
        if s is None:
            return None
        s = s.strip().rstrip(";").strip()
        return re.sub(r"\s+", " ", s).lower()
