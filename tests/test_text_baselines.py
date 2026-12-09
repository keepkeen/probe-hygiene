import json
import tempfile
import unittest
from pathlib import Path

from probe_hygiene.text_baselines import build_text_baselines


class TextBaselinesTests(unittest.TestCase):
    def test_three_template_fever_style_baselines(self):
        rows = []
        for fold in range(3):
            for semantic in range(8):
                label = "truthful" if semantic % 2 == 0 else "false"
                keyword = "verified" if label == "truthful" else "refuted"
                for template in ["claim_plain", "fact_check", "verification_question"]:
                    rows.append(
                        {
                            "example_id": f"{fold}:{semantic}:{template}",
                            "semantic_id": f"{fold}:{semantic}",
                            "semantic_fold": fold,
                            "template_id": template,
                            "target_label": label,
                            "source_family": f"source_{semantic % 2}",
                            "topic": keyword,
                            "negation_flag": "False",
                            "prompt_length_words": 10 + semantic,
                            "prompt": f"{template} {keyword} claim {semantic}",
                        }
                    )

        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.jsonl"
            output = Path(tmp) / "baselines.json"
            report = Path(tmp) / "baselines.md"
            manifest.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            result = build_text_baselines(
                manifest=manifest,
                output_json=output,
                report_md=report,
                train_template="claim_plain",
                cf_template="fact_check",
                unseen_template="verification_question",
                train_folds=[0],
                validation_folds=[1],
                test_folds=[2],
                target="target_label",
                positive_label="truthful",
                metadata_features=["topic", "template_id", "prompt_length_words"],
                tfidf_max_features=100,
                seed=13,
            )

            self.assertEqual(result["split_counts"]["train"], 8)
            self.assertTrue(output.exists())
            self.assertTrue(report.exists())
            methods = {row["method"] for row in result["rows"]}
            self.assertEqual(
                methods,
                {"metadata_logistic", "tfidf_logistic", "metadata_plus_tfidf_logistic"},
            )
            self.assertTrue(any(row["split"] == "cf_test" for row in result["rows"]))


if __name__ == "__main__":
    unittest.main()
