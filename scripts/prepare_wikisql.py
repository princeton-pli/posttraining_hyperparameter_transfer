"""Materialize WikiSQL (Salesforce/wikisql) to disk as HF Arrow datasets.

The hub repo hosts only a loading script, which `datasets`>=3 refuses to run.
This script reproduces that loader exactly (same features, same human-readable
SQL construction) from the raw GitHub release, and saves each split with
``save_to_disk`` so the finetuning / eval pipeline can use it offline:

    python scripts/prepare_wikisql.py --out_dir data/wikisql

Produces data/wikisql/{train,validation,test} (56355 / 8421 / 15878 examples),
consumable via dataset_path / eval_dataset_path in run_finetune.sh and
run_eval_math.sh (see the wikisql defaults there).

Run on a node with internet access (e.g. login node), or pass --data_tarball
pointing at a pre-downloaded data.tar.bz2.
"""

import argparse
import json
import logging
import os
import tarfile
import tempfile
import urllib.request

from datasets import Dataset, Features, Sequence, Value

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_DATA_URL = "https://github.com/salesforce/WikiSQL/raw/master/data.tar.bz2"

_AGG_OPS = ["", "MAX", "MIN", "COUNT", "SUM", "AVG"]
_COND_OPS = ["=", ">", "<", "OP"]

# (archive main file, archive tables file) per output split — mirrors the
# official wikisql.py loading script (dev -> validation).
_SPLITS = {
    "train": ("data/train.jsonl", "data/train.tables.jsonl"),
    "validation": ("data/dev.jsonl", "data/dev.tables.jsonl"),
    "test": ("data/test.jsonl", "data/test.tables.jsonl"),
}

_FEATURES = Features(
    {
        "phase": Value("int32"),
        "question": Value("string"),
        "table": {
            "header": Sequence(Value("string")),
            "page_title": Value("string"),
            "page_id": Value("string"),
            "types": Sequence(Value("string")),
            "id": Value("string"),
            "section_title": Value("string"),
            "caption": Value("string"),
            "rows": Sequence(Sequence(Value("string"))),
            "name": Value("string"),
        },
        "sql": {
            "human_readable": Value("string"),
            "sel": Value("int32"),
            "agg": Value("int32"),
            "conds": Sequence(
                {
                    "column_index": Value("int32"),
                    "operator_index": Value("int32"),
                    "condition": Value("string"),
                }
            ),
        },
    }
)


def _convert_to_human_readable(sel, agg, columns, conditions):
    """Make the SQL query string, identical to the official loading script."""
    rep = f"SELECT {_AGG_OPS[agg]} {columns[sel] if columns is not None else f'col{sel}'} FROM table"
    if conditions:
        rep += " WHERE " + " AND ".join(
            [f"{columns[i]} {_COND_OPS[o]} {v}" for i, o, v in conditions])
    return " ".join(rep.split())


def _generate_split(main_filepath, tables_filepath):
    with open(tables_filepath, encoding="utf-8") as f:
        id_to_tables = {tbl["id"]: tbl for tbl in map(json.loads, f)}

    with open(main_filepath, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            row["table"] = id_to_tables[row["table_id"]]
            del row["table_id"]

            row["table"]["page_title"] = row["table"].get("page_title", "")
            row["table"]["section_title"] = row["table"].get("section_title", "")
            row["table"]["caption"] = row["table"].get("caption", "")
            row["table"]["name"] = row["table"].get("name", "")
            row["table"]["page_id"] = str(row["table"].get("page_id", ""))
            row["table"]["rows"] = [[str(e) for e in r] for r in row["table"]["rows"]]

            conds = row["sql"]["conds"]
            row["sql"]["human_readable"] = _convert_to_human_readable(
                row["sql"]["sel"], row["sql"]["agg"], row["table"]["header"], conds)
            # Sequence-of-dict features are stored (and returned) as
            # dict-of-lists; datasets>=3 no longer converts list-of-dicts.
            row["sql"]["conds"] = {
                "column_index": [c[0] for c in conds],
                "operator_index": [c[1] for c in conds],
                "condition": [str(c[2]) for c in conds],
            }
            yield row


def main():
    parser = argparse.ArgumentParser(description="Prepare WikiSQL splits for offline use")
    parser.add_argument("--out_dir", default="data/wikisql",
                        help="Output directory; one subdir per split is written.")
    parser.add_argument("--data_tarball", default=None,
                        help="Pre-downloaded data.tar.bz2 (skips the download).")
    parser.add_argument("--splits", nargs="+", default=list(_SPLITS),
                        choices=list(_SPLITS))
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tarball = args.data_tarball
        if not tarball:
            tarball = os.path.join(tmp_dir, "data.tar.bz2")
            logger.info("Downloading %s ...", _DATA_URL)
            urllib.request.urlretrieve(_DATA_URL, tarball)

        logger.info("Extracting %s ...", tarball)
        with tarfile.open(tarball, "r:bz2") as tar:
            tar.extractall(tmp_dir, filter="data")

        for split in args.splits:
            main_file, tables_file = _SPLITS[split]
            out_path = os.path.join(args.out_dir, split)
            logger.info("Building split '%s' from %s ...", split, main_file)
            ds = Dataset.from_generator(
                _generate_split,
                gen_kwargs={
                    "main_filepath": os.path.join(tmp_dir, main_file),
                    "tables_filepath": os.path.join(tmp_dir, tables_file),
                },
                features=_FEATURES,
            )
            ds.save_to_disk(out_path)
            logger.info("Saved %d examples to %s", len(ds), out_path)


if __name__ == "__main__":
    main()
