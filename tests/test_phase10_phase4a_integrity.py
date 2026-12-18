"""Phase 4A tests: Identity normalization, human-only reporting, adjudication outcome accuracy, and peer guideline checks."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from aitel import (
    db,
    executive_dashboard,
    human_qa,
    language_studio,
    operations_dashboard,
    quality_studio,
    taxonomy,
    training_ops,
    video_lab,
)


class Phase4AIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.old_path = db.DB_PATH
        self.old_media = video_lab.MEDIA_ROOT
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        db.DB_PATH = root / "phase4a.db"
        video_lab.MEDIA_ROOT = root / "media"
        db.init_db()
        video_lab.init_video_db()

    def tearDown(self):
        db.DB_PATH = self.old_path
        video_lab.MEDIA_ROOT = self.old_media
        self.tmp.cleanup()

    def _seed_two_examples_and_guides(self):
        g1 = quality_studio.create_guideline(
            "Guide A",
            "Hindi-English code-switching",
            "Hinglish",
            "Assign Support or Billing.",
            {"Support": "Help request", "Billing": "Invoice/refund"},
            [{"input": "Refund karo", "label": "Billing"}],
            "curator",
        )
        g2 = quality_studio.create_guideline(
            "Guide B",
            "Hindi-English code-switching",
            "Hinglish",
            "Updated taxonomy.",
            {"Support": "Help request", "Billing": "Invoice/refund"},
            [{"input": "Refund karo", "label": "Billing"}],
            "curator",
        )
        e1 = quality_studio.create_example(
            "Mera refund check karein please.",
            "Hindi-English code-switching",
            "Hinglish",
            "curator",
            expected_annotators=2,
        )
        e2 = quality_studio.create_example(
            "Order dispatch delay update chahiye.",
            "Hindi-English code-switching",
            "Hinglish",
            "curator",
            expected_annotators=2,
        )
        return g1, g2, e1, e2

    def test_internal_whitespace_identity_normalization_in_agreement_and_summaries(self):
        g1, _, e1, e2 = self._seed_two_examples_and_guides()
        # Simulate two raw DB rows authored by the same human with different internal whitespace ("Alice  Ray" vs "alice ray").
        with db.connection() as c:
            c.execute(
                """INSERT INTO quality_annotations(
                    example_id, annotator, version, primary_label, labels_json, notes, evidence,
                    is_ambiguous, error_categories_json, guideline_id, status, source_origin
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (e1, "Alice   Ray", 1, "Billing", "{}", "n1", "ev1", 0, "[]", g1, "complete", "human"),
            )
            c.execute(
                """INSERT INTO quality_annotations(
                    example_id, annotator, version, primary_label, labels_json, notes, evidence,
                    is_ambiguous, error_categories_json, guideline_id, status, source_origin
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (e1, "  alice ray ", 2, "Support", "{}", "n2", "ev2", 0, "[]", g1, "complete", "human"),
            )
        # Must collapse to ONE annotator identity, NOT pair as 2 reviewers!
        latest = quality_studio._latest_real_completed()
        self.assertEqual(len(latest), 1)
        self.assertEqual(taxonomy.normalize_identity(latest[0]["annotator"]), "alice ray")
        report = quality_studio.agreement_report()
        self.assertEqual(report["paired_examples"], 0)
        summary = quality_studio.reviewer_quality_summary()
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["paired_examples"], 0)

        # Direct check on _agreement_stats filtering out internal-whitespace duplicates.
        direct = quality_studio._agreement_stats([(e2, {"annotator": "Alice  Ray", "primary_label": "A", "task_type": "T"}, {"annotator": "alice ray", "primary_label": "A", "task_type": "T"})])
        self.assertEqual(direct["paired_examples"], 0)
        # Label internal whitespace also normalizes in _agreement_stats.
        lbl_direct = quality_studio._agreement_stats([
            (e1, {"annotator": "Ann A", "primary_label": "Support  Request", "task_type": "T"}, {"annotator": "Ann B", "primary_label": "support request", "task_type": "T"}),
            (e2, {"annotator": "Ann A", "primary_label": "Billing", "task_type": "T"}, {"annotator": "Ann B", "primary_label": "Billing", "task_type": "T"}),
        ])
        self.assertEqual(lbl_direct["agreement_count"], 2)
        self.assertEqual(lbl_direct["exact_agreement"], 1.0)

    def test_ai_suggestions_and_demo_records_excluded_from_human_reporting(self):
        g1, _, e1, _ = self._seed_two_examples_and_guides()
        # Import synthetic demo examples & write a synthetic demo annotation + AI suggestion + draft.
        quality_studio.import_demo_dataset()
        demo_ex = quality_studio.examples(include_demo=True)
        demo_id = next(x["id"] for x in demo_ex if x["is_demo"])
        quality_studio.save_annotation(demo_id, "Human Worker", "Positive", {}, "demo", "demo ev", False, [], None, "complete")

        # AI-suggested annotation + AI correction on real example + incomplete draft + real human annotation.
        quality_studio.save_annotation(
            e1, "AI Draft Bot", "Billing", {}, "ai note", "ai ev", False, [], g1, "complete", source_origin="ai_suggestion"
        )
        quality_studio.save_annotation(
            e1, "AI Draft Bot", "Support", {}, "ai note v2", "ai ev", False, [], g1, "complete", source_origin="ai_suggestion"
        )
        quality_studio.save_annotation(
            e1, "Draft Worker", "DraftVal", {}, "wip", "ev", False, [], g1, "draft", source_origin="human"
        )
        quality_studio.save_annotation(
            e1, "Human Worker", "Billing", {}, "real note", "real ev", False, [], g1, "complete", source_origin="human"
        )
        # Language review: one complete real human + one AI suggestion draft.
        scores = {k: 4 for k in language_studio.DIMENSIONS}
        language_studio.save(
            language_studio.DIRECTIONS[2], language_studio.STYLES[2],
            "Source text", "Candidate text", "Corrected text", scores, [], {"meaning_preservation": "ok"},
            "rationale", "Human Worker", example_id=e1, guideline_id=g1, status="complete", source_origin="human",
        )
        language_studio.save(
            language_studio.DIRECTIONS[2], language_studio.STYLES[2],
            "Source 2", "Candidate 2", "Corrected 2", scores, [], {"meaning_preservation": "ai"},
            "rationale", "AI Lang Bot", example_id=e1, guideline_id=g1, status="complete", source_origin="ai_suggestion",
        )

        # AI identities must not be registered or counted in human reporting.
        identities = {e["evaluator_key"] for e in training_ops.discover_evaluators()}
        self.assertIn("human worker", identities)
        self.assertNotIn("ai draft bot", identities)
        self.assertNotIn("ai lang bot", identities)

        pid = training_ops.register_evaluator("Human Worker")
        rep = training_ops.performance_report(pid)
        self.assertEqual(rep["productivity"]["by_workflow"]["quality annotation versions"], 1)
        self.assertEqual(rep["productivity"]["by_workflow"]["Hindi-English reviews"], 1)

        qs_dash = quality_studio.dashboard()
        self.assertEqual(qs_dash["annotated_examples"], 1)
        qs_rev = {r["reviewer"]: r for r in quality_studio.reviewer_quality_summary()}
        self.assertNotIn("AI Draft Bot", qs_rev)
        self.assertEqual(qs_rev["Human Worker"]["completed_reviews"], 1)
        self.assertEqual(qs_rev["Draft Worker"]["completed_reviews"], 0)
        self.assertEqual(qs_rev["Draft Worker"]["draft_reviews"], 1)

        exec_sum = executive_dashboard.summary()
        self.assertEqual(exec_sum["top_metrics"]["completed_real_quality_annotations"], 1)
        self.assertEqual(exec_sum["annotation_quality"]["reviewer_labels"], 1)
        self.assertEqual(exec_sum["language"]["correction_count"], 1)

        ops_sum = operations_dashboard.summary()
        self.assertEqual(ops_sum["annotation_operations"]["completed_quality_annotations"], 1)
        self.assertEqual(ops_sum["annotation_operations"]["corrected_annotation_versions"], 0)

    def test_adjudication_outcomes_and_peer_guideline_matching_in_training_ops(self):
        g1, g2, e1, e2 = self._seed_two_examples_and_guides()
        e3 = quality_studio.create_example("Extra example 3", "Hindi-English code-switching", "Hinglish", "curator")
        e4 = quality_studio.create_example("Extra example 4", "Hindi-English code-switching", "Hinglish", "curator")

        # e1: paired under matched g1 -> accepted_a credits Ann A (Billing), not Ann B (Support).
        a1 = quality_studio.save_annotation(e1, "Ann A", "Billing", {}, "n", "ev", False, [], g1, "complete")
        b1 = quality_studio.save_annotation(e1, "Ann B", "Support", {}, "n", "ev", False, [], g1, "complete")
        human_qa.submit_adjudication(e1, a1, b1, "Judge", "accepted_a", "Ann A is right.")

        # e2: paired under matched g1 -> both_rejected must NEVER credit accuracy!
        a2 = quality_studio.save_annotation(e2, "Ann A", "Both Rejected", {}, "n", "ev", False, [], g1, "complete")
        b2 = quality_studio.save_annotation(e2, "Ann B", "Support", {}, "n", "ev", False, [], g1, "complete")
        human_qa.submit_adjudication(e2, a2, b2, "Judge", "both_rejected", "Both wrong.")

        # e3: paired under matched g1 -> escalated must NEVER credit accuracy!
        a3 = quality_studio.save_annotation(e3, "Ann A", "Escalated", {}, "n", "ev", False, [], g1, "complete")
        b3 = quality_studio.save_annotation(e3, "Ann B", "Support", {}, "n", "ev", False, [], g1, "complete")
        human_qa.submit_adjudication(e3, a3, b3, "Judge", "escalated", "Escalated.")

        # e4: mismatched guidelines (g1 vs g2) -> MUST NOT enter peer agreement!
        quality_studio.save_annotation(e4, "Ann A", "Billing", {}, "n", "ev", False, [], g1, "complete")
        quality_studio.save_annotation(e4, "Ann B", "Billing", {}, "n", "ev", False, [], g2, "complete")

        # e5: unlinked guideline (None) -> MUST NOT enter peer agreement!
        e5 = quality_studio.create_example("Extra example 5", "Hindi-English code-switching", "Hinglish", "curator")
        quality_studio.save_annotation(e5, "Ann A", "Billing", {}, "n", "ev", False, [], None, "complete")
        quality_studio.save_annotation(e5, "Ann B", "Billing", {}, "n", "ev", False, [], None, "complete")

        training_ops.discover_evaluators()
        id_a = training_ops.register_evaluator("Ann A")
        id_b = training_ops.register_evaluator("Ann B")
        rep_a = training_ops.performance_report(id_a)
        rep_b = training_ops.performance_report(id_b)

        # Only e1's final accepted_a enters adjudication reference accuracy (n=1).
        self.assertEqual(rep_a["quality"]["reference_total"], 1)
        self.assertEqual(rep_a["quality"]["reference_correct"], 1)
        self.assertEqual(rep_a["quality"]["reference_accuracy"], 1.0)
        self.assertEqual(rep_b["quality"]["reference_total"], 1)
        self.assertEqual(rep_b["quality"]["reference_correct"], 0)
        self.assertEqual(rep_b["quality"]["reference_accuracy"], 0.0)

        # Peer comparison includes ONLY e1, e2, e3 (matched guideline g1); e4 (mismatch) and e5 (unlinked) excluded!
        self.assertEqual(rep_a["quality"]["peer_agreement_n"], 3)
        self.assertEqual(rep_b["quality"]["peer_agreement_n"], 3)


if __name__ == "__main__":
    unittest.main()
