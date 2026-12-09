import unittest
from collections import Counter

from probe_hygiene.fever_page_folds import (
    DETERMINISTIC_FOLD_PROTOCOL,
    SEEDED_FOLD_PROTOCOL,
    assign_groups_to_folds,
    build_page_disjoint_rows,
    connected_page_components,
)


class FeverPageFoldTests(unittest.TestCase):
    def test_unseeded_assignment_preserves_deterministic_v2_snapshot(self):
        group_labels = {
            f"component::{index:02d}": Counter({"false" if index % 2 else "truthful": 1})
            for index in range(10)
        }
        self.assertEqual(
            assign_groups_to_folds(group_labels, num_folds=5),
            {
                "component::00": 1,
                "component::01": 0,
                "component::02": 0,
                "component::03": 4,
                "component::04": 2,
                "component::05": 1,
                "component::06": 3,
                "component::07": 2,
                "component::08": 4,
                "component::09": 3,
            },
        )

    def test_seeded_assignment_is_reproducible_and_seed_sensitive(self):
        group_labels = {
            f"component::{index:02d}": Counter({"false" if index % 2 else "truthful": 1})
            for index in range(30)
        }
        first = assign_groups_to_folds(
            group_labels,
            num_folds=5,
            assignment_seed=40001,
        )
        repeated = assign_groups_to_folds(
            group_labels,
            num_folds=5,
            assignment_seed=40001,
        )
        second = assign_groups_to_folds(
            group_labels,
            num_folds=5,
            assignment_seed=40002,
        )
        self.assertEqual(first, repeated)
        self.assertNotEqual(first, second)

    def test_pages_are_disjoint_and_variants_share_fold(self):
        rows = []
        for page_index in range(20):
            page = f"page-{page_index}"
            for example_index in range(4):
                semantic_id = f"{page}-{example_index}"
                label = "truthful" if (page_index + example_index) % 2 else "false"
                for template in ["claim_plain", "fact_check", "verification_question"]:
                    rows.append(
                        {
                            "semantic_id": semantic_id,
                            "example_id": f"{semantic_id}-{template}",
                            "template_id": template,
                            "target_label": label,
                            "evidence_wiki_url": page,
                            "semantic_fold": example_index % 5,
                        }
                    )
        output, summary = build_page_disjoint_rows(
            rows,
            primary_template="claim_plain",
            group_field="evidence_wiki_url",
            num_folds=5,
        )
        self.assertEqual(summary["cross_fold_group_overlap"], 0)
        self.assertEqual(summary["protocol"], DETERMINISTIC_FOLD_PROTOCOL)
        self.assertNotIn("assignment_seed", summary)
        self.assertEqual(summary["num_groups"], 20)
        by_page = {}
        by_semantic = {}
        for row in output:
            by_page.setdefault(row["page_group"], set()).add(row["semantic_fold"])
            by_semantic.setdefault(row["semantic_id"], set()).add(row["semantic_fold"])
            self.assertIn("random_semantic_fold", row)
        self.assertTrue(all(len(folds) == 1 for folds in by_page.values()))
        self.assertTrue(all(len(folds) == 1 for folds in by_semantic.values()))
        for fold in summary["folds"].values():
            counts = fold["label_counts"]
            self.assertLessEqual(abs(counts["truthful"] - counts["false"]), 2)

    def test_all_evidence_pages_form_connected_components(self):
        component_by_semantic, component_members, component_pages = connected_page_components(
            {
                "s1": ["A", "B"],
                "s2": ["B", "C"],
                "s3": ["D"],
                "s4": [],
            }
        )
        self.assertEqual(component_by_semantic["s1"], component_by_semantic["s2"])
        self.assertNotEqual(component_by_semantic["s1"], component_by_semantic["s3"])
        merged = component_by_semantic["s1"]
        self.assertEqual(component_members[merged], {"s1", "s2"})
        self.assertEqual(component_pages[merged], {"A", "B", "C"})

    def test_secondary_evidence_pages_cannot_cross_folds(self):
        rows = []
        labels = {"s1": "false", "s2": "truthful", "s3": "false", "s4": "truthful"}
        for semantic_id, label in labels.items():
            for template in ["claim_plain", "fact_check"]:
                rows.append(
                    {
                        "semantic_id": semantic_id,
                        "example_id": f"{semantic_id}-{template}",
                        "template_id": template,
                        "target_label": label,
                        "evidence_wiki_url": semantic_id,
                        "semantic_fold": 0,
                    }
                )
        output, summary = build_page_disjoint_rows(
            rows,
            primary_template="claim_plain",
            group_field="evidence_wiki_url",
            num_folds=2,
            semantic_page_sets={
                "s1": ["A", "B"],
                "s2": ["B", "C"],
                "s3": ["D"],
                "s4": [],
            },
        )
        folds = {}
        for row in output:
            folds.setdefault(row["semantic_id"], set()).add(row["semantic_fold"])
        self.assertEqual(folds["s1"], folds["s2"])
        self.assertEqual(summary["cross_fold_page_overlap"], 0)
        self.assertEqual(summary["num_evidence_pages"], 4)
        self.assertEqual(summary["multi_page_semantic_items"], 2)

    def test_supplied_semantic_page_sets_require_every_semantic_id(self):
        rows = [
            {
                "semantic_id": semantic_id,
                "example_id": semantic_id,
                "template_id": "claim_plain",
                "target_label": label,
                "evidence_wiki_url": semantic_id,
                "semantic_fold": 0,
            }
            for semantic_id, label in (("s1", "false"), ("s2", "truthful"))
        ]
        with self.assertRaisesRegex(ValueError, "missing semantic_id 's2'"):
            build_page_disjoint_rows(
                rows,
                primary_template="claim_plain",
                group_field="evidence_wiki_url",
                num_folds=2,
                semantic_page_sets={"s1": []},
            )

    def test_seeded_components_and_pages_remain_disjoint(self):
        rows = []
        semantic_pages = {}
        for index in range(12):
            semantic_id = f"s{index}"
            semantic_pages[semantic_id] = [f"page-{index}", f"bridge-{index // 2}"]
            for template in ["claim_plain", "fact_check"]:
                rows.append(
                    {
                        "semantic_id": semantic_id,
                        "example_id": f"{semantic_id}-{template}",
                        "template_id": template,
                        "target_label": "truthful" if index % 2 else "false",
                        "evidence_wiki_url": f"page-{index}",
                        "semantic_fold": index % 5,
                    }
                )
        output, summary = build_page_disjoint_rows(
            rows,
            primary_template="claim_plain",
            group_field="evidence_wiki_url",
            num_folds=5,
            semantic_page_sets=semantic_pages,
            assignment_seed=40001,
        )
        self.assertEqual(summary["protocol"], SEEDED_FOLD_PROTOCOL)
        self.assertEqual(summary["assignment_seed"], 40001)
        self.assertEqual(summary["cross_fold_group_overlap"], 0)
        self.assertEqual(summary["cross_fold_page_overlap"], 0)
        component_folds = {}
        page_folds = {}
        for row in output:
            component_folds.setdefault(row["page_component"], set()).add(row["page_fold"])
            for page in row["evidence_wiki_urls"]:
                page_folds.setdefault(page, set()).add(row["page_fold"])
        self.assertTrue(all(len(folds) == 1 for folds in component_folds.values()))
        self.assertTrue(all(len(folds) == 1 for folds in page_folds.values()))


if __name__ == "__main__":
    unittest.main()
