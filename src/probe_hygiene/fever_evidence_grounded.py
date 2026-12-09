"""Build a compact evidence-grounded FEVER subset from the official Wikipedia archive."""

from __future__ import annotations

import argparse
import io
import json
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from probe_hygiene.activations import sha256_file
from probe_hygiene.fever_nested_selection import write_json, write_jsonl
from probe_hygiene.probe import read_jsonl

VALID_LABELS = {"SUPPORTS": "truthful", "REFUTES": "false"}


def normalized_evidence_sets(row: Mapping[str, Any]) -> List[List[Tuple[str, int]]]:
    output = []
    seen = set()
    for group in row.get("evidence", []):
        pairs = sorted(
            {
                (unicodedata.normalize("NFC", str(item[2])), int(item[3]))
                for item in group
                if len(item) >= 4 and item[2] is not None and item[3] is not None
            }
        )
        key = tuple(pairs)
        if pairs and key not in seen:
            output.append(pairs)
            seen.add(key)
    return output


def canonical_evidence_set(sets: Sequence[Sequence[Tuple[str, int]]]) -> List[Tuple[str, int]]:
    if not sets:
        raise ValueError("A binary FEVER claim has no complete evidence set")
    return list(min(sets, key=lambda group: (len(group), list(group))))


def parse_page_lines(value: str) -> Dict[int, str]:
    output: Dict[int, str] = {}
    for raw_line in value.splitlines():
        fields = raw_line.split("\t")
        if not fields or not fields[0]:
            continue
        try:
            sentence_id = int(fields[0])
        except ValueError:
            continue
        sentence = fields[1] if len(fields) > 1 else ""
        output[sentence_id] = sentence
    return output


def scan_wikipedia_archive(
    archive_path: Path,
    needed_pages: set[str],
) -> Dict[str, Dict[str, Any]]:
    found: Dict[str, Dict[str, Any]] = {}
    with zipfile.ZipFile(archive_path) as archive:
        members = sorted(
            name
            for name in archive.namelist()
            if name.startswith("wiki-pages/") and name.endswith(".jsonl")
        )
        for member in members:
            with archive.open(member) as binary_handle:
                with io.TextIOWrapper(binary_handle, encoding="utf-8") as handle:
                    for line in handle:
                        row = json.loads(line)
                        page_id = unicodedata.normalize("NFC", str(row.get("id", "")))
                        if page_id not in needed_pages:
                            continue
                        if page_id in found:
                            raise ValueError(f"Duplicate Wikipedia page: {page_id}")
                        found[page_id] = {
                            "page_id": page_id,
                            "text": str(row.get("text", "")),
                            "sentences": parse_page_lines(str(row.get("lines", ""))),
                            "archive_member": member,
                        }
            if len(found) == len(needed_pages):
                break
    missing = sorted(needed_pages - set(found))
    if missing:
        raise ValueError(f"Missing {len(missing)} evidence pages; first: {missing[:5]}")
    return found


def binary_claims(rows: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return [dict(row) for row in rows if str(row.get("label")) in VALID_LABELS]


def build_evidence_subset(
    *,
    raw_claims_path: Path,
    wikipedia_archive_path: Path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    claims = binary_claims(read_jsonl(raw_claims_path))
    evidence_sets_by_claim: Dict[int, List[List[Tuple[str, int]]]] = {}
    all_pairs: set[Tuple[str, int]] = set()
    for claim in claims:
        claim_id = int(claim["id"])
        evidence_sets = normalized_evidence_sets(claim)
        if not evidence_sets:
            raise ValueError(f"Binary claim {claim_id} has no evidence")
        evidence_sets_by_claim[claim_id] = evidence_sets
        for group in evidence_sets:
            all_pairs.update(group)
    needed_pages = {page_id for page_id, _sentence_id in all_pairs}
    pages = scan_wikipedia_archive(wikipedia_archive_path, needed_pages)

    sentence_rows = []
    sentence_lookup: Dict[Tuple[str, int], str] = {}
    for page_id, sentence_id in sorted(all_pairs):
        page_sentences = pages[page_id]["sentences"]
        if sentence_id not in page_sentences:
            raise ValueError(f"Missing evidence sentence {page_id}:{sentence_id}")
        sentence = str(page_sentences[sentence_id])
        if not sentence.strip():
            raise ValueError(f"Empty evidence sentence {page_id}:{sentence_id}")
        sentence_lookup[(page_id, sentence_id)] = sentence
        sentence_rows.append(
            {
                "page_id": page_id,
                "sentence_id": sentence_id,
                "sentence": sentence,
            }
        )

    claim_rows = []
    canonical_sizes = Counter()
    for claim in sorted(claims, key=lambda row: int(row["id"])):
        claim_id = int(claim["id"])
        evidence_sets = evidence_sets_by_claim[claim_id]
        canonical = canonical_evidence_set(evidence_sets)
        canonical_sizes[len(canonical)] += 1
        canonical_rows = [
            {
                "page_id": page_id,
                "sentence_id": sentence_id,
                "sentence": sentence_lookup[(page_id, sentence_id)],
            }
            for page_id, sentence_id in canonical
        ]
        evidence_text = "\n".join(
            f"[Page: {item['page_id']}; sentence {item['sentence_id']}] {item['sentence']}"
            for item in canonical_rows
        )
        claim_rows.append(
            {
                "semantic_id": f"fever:{claim_id}",
                "fever_id": claim_id,
                "claim": str(claim["claim"]),
                "fever_label": str(claim["label"]),
                "target_label": VALID_LABELS[str(claim["label"])],
                "all_gold_evidence_sets": [
                    [
                        {"page_id": page_id, "sentence_id": sentence_id}
                        for page_id, sentence_id in group
                    ]
                    for group in evidence_sets
                ],
                "canonical_evidence": canonical_rows,
                "canonical_evidence_text": evidence_text,
                "canonical_evidence_selection": (
                    "shortest complete normalized gold evidence set; "
                    "ties broken lexicographically by (page_id, sentence_id)"
                ),
            }
        )

    page_rows = [
        {
            "page_id": page_id,
            "text": str(pages[page_id]["text"]),
            "sentences": [
                {"sentence_id": sentence_id, "sentence": sentence}
                for sentence_id, sentence in sorted(pages[page_id]["sentences"].items())
            ],
            "archive_member": str(pages[page_id]["archive_member"]),
        }
        for page_id in sorted(pages)
    ]
    label_counts = Counter(str(row["target_label"]) for row in claim_rows)
    summary = {
        "protocol": "phase39_fever_official_evidence_subset_v1",
        "source_claims": str(raw_claims_path),
        "source_claims_sha256": sha256_file(raw_claims_path),
        "wikipedia_archive": str(wikipedia_archive_path),
        "wikipedia_archive_sha256": sha256_file(wikipedia_archive_path),
        "canonical_evidence_selection": (
            "shortest complete normalized gold evidence set; ties broken lexicographically"
        ),
        "num_binary_claims": len(claim_rows),
        "label_counts": dict(sorted(label_counts.items())),
        "num_evidence_pages_all_sets": len(page_rows),
        "num_evidence_sentences_all_sets": len(sentence_rows),
        "canonical_evidence_set_size_counts": {
            str(key): value for key, value in sorted(canonical_sizes.items())
        },
        "sampling": "none",
    }
    return summary, claim_rows, sentence_rows, page_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-claims", type=Path, required=True)
    parser.add_argument("--wikipedia-archive", type=Path, required=True)
    parser.add_argument("--output-claims", type=Path, required=True)
    parser.add_argument("--output-sentences", type=Path, required=True)
    parser.add_argument("--output-pages", type=Path, required=True)
    parser.add_argument("--output-summary", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary, claims, sentences, pages = build_evidence_subset(
        raw_claims_path=args.raw_claims,
        wikipedia_archive_path=args.wikipedia_archive,
    )
    write_jsonl(claims, args.output_claims)
    write_jsonl(sentences, args.output_sentences)
    write_jsonl(pages, args.output_pages)
    summary = {
        **summary,
        "output_claims": str(args.output_claims),
        "output_claims_sha256": sha256_file(args.output_claims),
        "output_sentences": str(args.output_sentences),
        "output_sentences_sha256": sha256_file(args.output_sentences),
        "output_pages": str(args.output_pages),
        "output_pages_sha256": sha256_file(args.output_pages),
    }
    write_json(summary, args.output_summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
