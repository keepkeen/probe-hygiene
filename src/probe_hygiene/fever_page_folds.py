"""Build deterministic evidence-page-disjoint FEVER folds."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from probe_hygiene.manifest import stable_hash, write_jsonl, write_summary
from probe_hygiene.probe import read_jsonl

DETERMINISTIC_FOLD_PROTOCOL = "phase38_all_evidence_page_component_disjoint_v2"
SEEDED_FOLD_PROTOCOL = "phase40_seeded_all_evidence_page_component_disjoint_v1"


def seeded_rank(assignment_seed: int, *parts: object) -> int:
    payload = "\0".join([str(int(assignment_seed)), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest(), "big")


def group_key(row: Mapping[str, Any], group_field: str) -> str:
    value = str(row.get(group_field, "")).strip()
    if value:
        return value
    return f"missing::{row['semantic_id']}"


def read_fever_evidence_pages(path: Path) -> Dict[str, List[str]]:
    output: Dict[str, List[str]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            row_id = str(row.get("id", "")).strip()
            if not row_id:
                continue
            pages: Set[str] = set()
            evidence = row.get("evidence", [])
            if isinstance(evidence, list):
                for group in evidence:
                    if not isinstance(group, list):
                        continue
                    for item in group:
                        if not isinstance(item, list) or len(item) < 3 or not item[2]:
                            continue
                        pages.add(str(item[2]))
            output[f"fever:{row_id}"] = sorted(pages)
    return output


def connected_page_components(
    semantic_pages: Mapping[str, Sequence[str]],
) -> Tuple[Dict[str, str], Dict[str, Set[str]], Dict[str, Set[str]]]:
    parent = {semantic_id: semantic_id for semantic_id in semantic_pages}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return
        if stable_hash(left_root) <= stable_hash(right_root):
            parent[right_root] = left_root
        else:
            parent[left_root] = right_root

    page_owner: Dict[str, str] = {}
    for semantic_id, pages in semantic_pages.items():
        for page in set(str(item) for item in pages if str(item)):
            if page in page_owner:
                union(semantic_id, page_owner[page])
            else:
                page_owner[page] = semantic_id

    members_by_root: Dict[str, Set[str]] = defaultdict(set)
    for semantic_id in semantic_pages:
        members_by_root[find(semantic_id)].add(semantic_id)
    component_by_semantic: Dict[str, str] = {}
    component_members: Dict[str, Set[str]] = {}
    component_pages: Dict[str, Set[str]] = {}
    for members in members_by_root.values():
        component_id = "component::" + min(members, key=lambda item: (stable_hash(item), item))
        component_members[component_id] = set(members)
        component_pages[component_id] = {
            page for semantic_id in members for page in semantic_pages[semantic_id] if page
        }
        for semantic_id in members:
            component_by_semantic[semantic_id] = component_id
    return component_by_semantic, component_members, component_pages


def assignment_objective(
    fold_counts: Sequence[Counter[str]],
    fold_sizes: Sequence[int],
    *,
    labels: Sequence[str],
) -> Tuple[int, int, int]:
    label_spread = sum(
        (
            max(counts[label] for counts in fold_counts)
            - min(counts[label] for counts in fold_counts)
        )
        ** 2
        for label in labels
    )
    size_spread = (max(fold_sizes) - min(fold_sizes)) ** 2
    squared_load = sum(count**2 for counts in fold_counts for count in counts.values())
    return int(label_spread), int(size_spread), int(squared_load)


def assign_groups_to_folds(
    group_labels: Mapping[str, Counter[str]],
    *,
    num_folds: int,
    assignment_seed: Optional[int] = None,
) -> Dict[str, int]:
    if num_folds < 2:
        raise ValueError("num_folds must be at least two")
    labels = sorted({label for counts in group_labels.values() for label in counts})
    if len(labels) < 2:
        raise ValueError("Page-heldout assignment requires at least two labels")
    fold_counts = [Counter() for _ in range(num_folds)]
    fold_sizes = [0 for _ in range(num_folds)]
    assignments: Dict[str, int] = {}
    if assignment_seed is None:
        ordered_groups = sorted(
            group_labels,
            key=lambda group: (
                -sum(group_labels[group].values()),
                -max(group_labels[group].values()),
                stable_hash(group),
            ),
        )
    else:
        ordered_groups = sorted(
            group_labels,
            key=lambda group: (
                -sum(group_labels[group].values()),
                seeded_rank(assignment_seed, "component", group),
            ),
        )
    for group in ordered_groups:
        counts = group_labels[group]
        size = sum(counts.values())
        candidates = []
        for fold in range(num_folds):
            trial_counts = [item.copy() for item in fold_counts]
            trial_sizes = list(fold_sizes)
            trial_counts[fold].update(counts)
            trial_sizes[fold] += size
            objective = assignment_objective(
                trial_counts,
                trial_sizes,
                labels=labels,
            )
            if assignment_seed is None:
                candidates.append((objective, trial_sizes[fold], fold))
            else:
                candidates.append(
                    (
                        objective,
                        seeded_rank(assignment_seed, "fold", group, fold),
                        fold,
                    )
                )
        selected_fold = int(min(candidates)[-1])
        assignments[group] = int(selected_fold)
        fold_counts[selected_fold].update(counts)
        fold_sizes[selected_fold] += size
    return assignments


def build_page_disjoint_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    primary_template: str,
    group_field: str,
    num_folds: int,
    semantic_page_sets: Optional[Mapping[str, Sequence[str]]] = None,
    assignment_seed: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    base_rows: Dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if str(row.get("template_id")) != primary_template:
            continue
        semantic_id = str(row["semantic_id"])
        if semantic_id in base_rows:
            raise ValueError(f"Duplicate primary row for {semantic_id}")
        base_rows[semantic_id] = row
    if not base_rows:
        raise ValueError("No primary-template rows found")

    pages_by_semantic: Dict[str, List[str]] = {}
    for semantic_id, row in base_rows.items():
        if semantic_page_sets is None:
            group = group_key(row, group_field)
            pages_by_semantic[semantic_id] = [] if group.startswith("missing::") else [group]
        else:
            if semantic_id not in semantic_page_sets:
                raise ValueError(f"semantic_page_sets is missing semantic_id {semantic_id!r}")
            pages_by_semantic[semantic_id] = sorted(
                {str(item) for item in semantic_page_sets[semantic_id] if str(item)}
            )
    semantic_groups, component_members, component_pages = connected_page_components(
        pages_by_semantic
    )
    group_labels: Dict[str, Counter[str]] = defaultdict(Counter)
    for semantic_id, row in base_rows.items():
        group_labels[semantic_groups[semantic_id]][str(row["target_label"])] += 1
    assignments = assign_groups_to_folds(
        group_labels,
        num_folds=num_folds,
        assignment_seed=assignment_seed,
    )
    fold_protocol = DETERMINISTIC_FOLD_PROTOCOL if assignment_seed is None else SEEDED_FOLD_PROTOCOL

    output: List[Dict[str, Any]] = []
    for source in rows:
        semantic_id = str(source["semantic_id"])
        if semantic_id not in semantic_groups:
            raise ValueError(f"Missing primary row for semantic item {semantic_id}")
        page_fold = int(assignments[semantic_groups[semantic_id]])
        row = dict(source)
        row["random_semantic_fold"] = int(source["semantic_fold"])
        row["page_group"] = semantic_groups[semantic_id]
        row["page_component"] = semantic_groups[semantic_id]
        row["evidence_wiki_urls"] = pages_by_semantic[semantic_id]
        row["page_fold"] = page_fold
        row["semantic_fold"] = page_fold
        row["fold_protocol"] = fold_protocol
        output.append(row)

    fold_label_counts: Dict[int, Counter[str]] = defaultdict(Counter)
    fold_groups: Dict[int, set[str]] = defaultdict(set)
    fold_semantics: Dict[int, set[str]] = defaultdict(set)
    for semantic_id, row in base_rows.items():
        group = semantic_groups[semantic_id]
        fold = assignments[group]
        fold_label_counts[fold][str(row["target_label"])] += 1
        fold_groups[fold].add(group)
        fold_semantics[fold].add(semantic_id)
    group_sets = [fold_groups[fold] for fold in range(num_folds)]
    cross_fold_overlap = sum(
        len(group_sets[left].intersection(group_sets[right]))
        for left in range(num_folds)
        for right in range(left + 1, num_folds)
    )
    page_folds: Dict[str, Set[int]] = defaultdict(set)
    for semantic_id, pages in pages_by_semantic.items():
        fold = assignments[semantic_groups[semantic_id]]
        for page in pages:
            page_folds[page].add(fold)
    cross_fold_pages = sorted(page for page, folds in page_folds.items() if len(folds) > 1)
    summary = {
        "protocol": fold_protocol,
        "primary_template": primary_template,
        "group_field": group_field,
        "num_folds": num_folds,
        "num_rows": len(output),
        "num_semantic_items": len(base_rows),
        "num_groups": len(group_labels),
        "num_components": len(component_members),
        "num_evidence_pages": len(page_folds),
        "multi_page_semantic_items": sum(len(pages) > 1 for pages in pages_by_semantic.values()),
        "missing_group_count": sum(not pages for pages in pages_by_semantic.values()),
        "cross_fold_group_overlap": int(cross_fold_overlap),
        "cross_fold_page_overlap": len(cross_fold_pages),
        "cross_fold_pages": cross_fold_pages,
        "folds": {
            str(fold): {
                "semantic_items": len(fold_semantics[fold]),
                "groups": len(fold_groups[fold]),
                "label_counts": dict(fold_label_counts[fold]),
            }
            for fold in range(num_folds)
        },
        "assignment_sha256": hashlib_sha256(assignments),
        "assignment": dict(sorted(assignments.items())),
        "component_page_counts": {
            component: len(component_pages[component]) for component in sorted(component_pages)
        },
    }
    if assignment_seed is not None:
        summary["assignment_seed"] = int(assignment_seed)
    return output, summary


def hashlib_sha256(value: Mapping[str, Any]) -> str:
    import hashlib

    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_page_disjoint_manifest(
    *,
    source: Path,
    output: Path,
    primary_template: str,
    group_field: str,
    num_folds: int,
    raw_fever: Optional[Path] = None,
    assignment_seed: Optional[int] = None,
) -> Dict[str, Any]:
    semantic_page_sets = read_fever_evidence_pages(raw_fever) if raw_fever else None
    rows, summary = build_page_disjoint_rows(
        read_jsonl(source),
        primary_template=primary_template,
        group_field=group_field,
        num_folds=num_folds,
        semantic_page_sets=semantic_page_sets,
        assignment_seed=assignment_seed,
    )
    write_jsonl(rows, output)
    complete = {**summary, "source": str(source), "output": str(output)}
    summary_path = write_summary(complete, output)
    return {**complete, "summary_output": str(summary_path)}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--primary-template", default="claim_plain")
    parser.add_argument("--group-field", default="evidence_wiki_url")
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--raw-fever")
    parser.add_argument("--assignment-seed", type=int)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    summary = build_page_disjoint_manifest(
        source=Path(args.source),
        output=Path(args.output),
        primary_template=args.primary_template,
        group_field=args.group_field,
        num_folds=args.num_folds,
        raw_fever=Path(args.raw_fever) if args.raw_fever else None,
        assignment_seed=args.assignment_seed,
    )
    if not args.quiet:
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
