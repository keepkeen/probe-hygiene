"""Strip prediction JSONL to the fields needed for aggregate and paired statistics."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any, Iterator, Sequence

DEFAULT_FIELDS = (
    "model_id",
    "run_id",
    "selection_protocol",
    "eval_template",
    "representation",
    "layer",
    "config",
    "split",
    "semantic_id",
    "example_id",
    "template_id",
    "outer_test_fold",
    "row_index",
    "seed",
    "score",
    "y_pred",
    "y_true",
    "correct",
)


@contextmanager
def open_text(path: str, mode: str) -> Iterator[IO[str]]:
    if path == "-":
        yield sys.stdin if "r" in mode else sys.stdout
        return
    file_path = Path(path)
    if file_path.suffix == ".gz":
        with gzip.open(file_path, mode + "t", encoding="utf-8", newline="") as handle:
            yield handle
    else:
        with file_path.open(mode, encoding="utf-8", newline="") as handle:
            yield handle


def compact(input_path: str, output_path: str, fields: Sequence[str]) -> dict[str, Any]:
    digest = hashlib.sha256()
    rows = 0
    with open_text(input_path, "r") as source, open_text(output_path, "w") as destination:
        for line_no, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {input_path}:{line_no}: {exc}") from exc
            compact_row = {field: row[field] for field in fields if field in row}
            encoded = json.dumps(
                compact_row,
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            )
            destination.write(encoded + "\n")
            digest.update((encoded + "\n").encode("utf-8"))
            rows += 1
    return {"rows": rows, "uncompressed_sha256": digest.hexdigest(), "fields": list(fields)}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input JSONL or JSONL.GZ path.")
    parser.add_argument("--output", default="-", help="Output path, or '-' for stdout.")
    parser.add_argument(
        "--field",
        action="append",
        dest="fields",
        help="Field to retain. Repeat to override the default statistical field set.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = compact(args.input, args.output, tuple(args.fields or DEFAULT_FIELDS))
    print(json.dumps(summary, sort_keys=True), file=sys.stderr)


if __name__ == "__main__":
    main()
