"""Phase 3 tests: Human QA workflow, blind independent review, corrections, adjudication, metrics, and UI."""
from __future__ import annotations

import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from aitel import (
    dataset_qa,
    db,
    human_qa,
    language_studio as ls,
    quality_studio as qs,
    taxonomy,
    video_lab,
    workspace_pages,
)

ROOT = Path(__file__).resolve().parent.parent
BACKUP_V8_DB = (
    ROOT.parent
    / "work"
    / "aitel_v2.1.0_pre_phase3_backup_20261218_213835"
    / "aitel.db"
)


class Phase3HumanQATests(unittest.TestCase):
    def setUp(self):
        self.old_path = db.DB_PATH
        self.old_media = video_lab.MEDIA_ROOT
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        db.DB_PATH = root / "phase3.db"
        video_lab.MEDIA_ROOT = root / "media"
        db.init_db()
        video_lab.init_video_db()

    def tearDown(self):
        db.DB_PATH = self.old_path
        video_lab.MEDIA_ROOT = self.old_media
        self.tmp.cleanup()

    def _seed_guideline_and_example(self):
        gid = qs.create_guideline(
            "Hindi-English Intent Guideline",
            "Hindi-English code-switching",
            "Hindi-English",
            "Classify code-switched Hindi-English customer requests clearly.",
            {
                "Support Request": "User asks for assistance or updates",
                "Billing Inquiry": "User asks about invoices, charges, or refunds",
                "Feedback": "User shares satisfaction or complaints",
            },
            [{"input": "Mera bill double charge hua hai.", "label": "Billing Inquiry"}],
            "lead-curator",
            validation_mode="strict",
        )
        eid = qs.create_example(
            "Mera order abhi tak dispatch nahi hua hai, please status check karein.",
            "Hindi-English code-switching",
            "Hindi-English",
            "lead-curator",
            expected_annotators=2,
        )
        return gid, eid

    def test_v8_to_v9_additive_migration_and_integrity(self):
        if not BACKUP_V8_DB.exists():
            self.skipTest("Pre-Phase-3 v8 backup database is not present at expected sibling path.")
        copy_db = Path(self.tmp.name) / "v8_copy.db"
        shutil.copy2(BACKUP_V8_DB, copy_db)

        before = sqlite3.connect(f"file:{copy_db}?mode=ro", uri=True)
        try:
            self.assertEqual(before.execute("PRAGMA user_version").fetchone()[0], 8)
            before_datasets = before.execute("SELECT COUNT(*) FROM golden_datasets").fetchone()[0]
            before_ann_ds = before.execute("SELECT COUNT(*) FROM annotation_datasets").fetchone()[0]
        finally:
            before.close()

        db.DB_PATH = copy_db
        db.init_db()
        db.init_db()
        with db.connection() as c:
            self.assertEqual(c.execute("PRAGMA user_version").fetchone()[0], 11)
            self.assertEqual(c.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(c.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertEqual(c.execute("SELECT COUNT(*) FROM golden_datasets").fetchone()[0], before_datasets)
            self.assertEqual(c.execute("SELECT COUNT(*) FROM annotation_datasets").fetchone()[0], before_ann_ds)
            tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertIn("annotation_review_assignments", tables)
            ann_cols = {r["name"] for r in c.execute("PRAGMA table_info(quality_annotations)")}
            self.assertTrue({"review_workflow_status", "review_role", "source_origin", "correction_reason"}.issubset(ann_cols))

        self.assertEqual(db.safe_select("SELECT COUNT(*) AS n FROM annotation_review_assignments")[0]["n"], 0)

    def test_reviewer_assignment_lifecycle_and_self_review_guards(self):
        gid, eid = self._seed_guideline_and_example()
        ann_id = qs.save_annotation(
            eid,
            "Annotator Alpha",
            "Support Request",
            {"code_switched": True},
            "User asks to check dispatch status.",
            "please status check karein",
            False,
            [],
            gid,
            "complete",
        )

        # Self-assignment rejected at service layer (normalized identity).
        with self.assertRaises(ValueError):
            human_qa.assign_review("quality_annotation", ann_id, "  annotator alpha ", assigned_by="lead-curator")

        # Self-assignment also rejected directly at SQLite trigger level.
        with self.assertRaises(sqlite3.IntegrityError):
            with db.connection() as c:
                c.execute(
                    """INSERT INTO annotation_review_assignments(
                        target_type, target_id, assignment_role, original_annotator,
                        assigned_reviewer, assigned_by
                    ) VALUES('quality_annotation', ?, 'qa_review', 'Annotator Alpha', 'ANNOTATOR ALPHA', 'lead')""",
                    (ann_id,),
                )

        # Distinct reviewer assignment and start_review lifecycle.
        asg_id = human_qa.assign_review(
            "quality_annotation",
            ann_id,
            "QA Reviewer One",
            assignment_role="qa_review",
            assigned_by="lead-curator",
            comments="Verify Hindi-English intent label.",
        )
        items = human_qa.list_assignments(assigned_reviewer="  qa reviewer one  ")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["review_status"], "Pending")
        self.assertEqual(items[0]["original_annotator"], "Annotator Alpha")

        # Another reviewer cannot start QA Reviewer One's assignment.
        with self.assertRaises(ValueError):
            human_qa.start_review(asg_id, "Wrong Reviewer")

        started = human_qa.start_review(asg_id, "qa reviewer one")
        self.assertEqual(started["review_status"], "In Progress")

        rec = human_qa.get_review_detail("quality_annotation", ann_id)["record"]
        self.assertEqual(rec["review_workflow_status"], "In Progress")

    def test_independent_second_annotator_blind_review_isolation(self):
        gid, eid = self._seed_guideline_and_example()
        ann1_id = qs.save_annotation(
            eid,
            "Annotator A",
            "Support Request",
            {"priority": "normal"},
            "SECRET_RATIONALE_A_MUST_STAY_HIDDEN",
            "SECRET_EVIDENCE_A_MUST_STAY_HIDDEN",
            False,
            [],
            gid,
            "complete",
        )

        # Before Reviewer B submits, blind context must strictly conceal Annotator A's label and rationale.
        blind_ctx = human_qa.get_blind_review_context(eid, "Reviewer B")
        self.assertTrue(blind_ctx["blind_mode"])
        self.assertEqual(blind_ctx["hidden_peer_count"], 1)
        self.assertTrue(blind_ctx["can_submit_independent"])
        self.assertEqual(blind_ctx["peer_submissions"], [])
        self.assertNotIn("SECRET_RATIONALE_A_MUST_STAY_HIDDEN", str(blind_ctx))
        self.assertNotIn("SECRET_EVIDENCE_A_MUST_STAY_HIDDEN", str(blind_ctx))

        # Original annotator cannot submit the second independent annotation or edit first via blind flow.
        with self.assertRaises(ValueError):
            human_qa.submit_independent_annotation(
                eid,
                "  annotator a ",
                "Billing Inquiry",
                {},
                "Attempt to overwrite or double-annotate",
                "evidence",
                False,
                [],
                gid,
            )

        # Guideline version is required for independent second review.
        with self.assertRaises(ValueError):
            human_qa.submit_independent_annotation(
                eid,
                "Reviewer B",
                "Billing Inquiry",
                {},
                "Looks like billing",
                "dispatch",
                False,
                [],
                None,  # type: ignore[arg-type]
            )

        # Independent second submission succeeds and preserves first submission.
        ann2_id = human_qa.submit_independent_annotation(
            eid,
            "Reviewer B",
            "Billing Inquiry",
            {"escalate": False},
            "Independent interpretation of payment/order complaint.",
            "abhi tak dispatch nahi hua hai",
            True,
            ["incorrect_label"],
            gid,
        )
        self.assertNotEqual(ann1_id, ann2_id)

        # Duplicate independent submission by Reviewer B is blocked on blind interface (must use corrections).
        with self.assertRaises(ValueError):
            human_qa.submit_independent_annotation(
                eid,
                "reviewer b",
                "Feedback",
                {},
                "Trying to overwrite second review",
                "evidence",
                False,
                [],
                gid,
            )

        # Post-submission, Reviewer B can now compare both submissions.
        post_ctx = human_qa.get_blind_review_context(eid, "Reviewer B")
        self.assertFalse(post_ctx["blind_mode"])
        self.assertTrue(post_ctx["already_submitted"])
        self.assertEqual(post_ctx["own_submission"]["review_role"], "independent_reviewer")
        self.assertEqual(len(post_ctx["peer_submissions"]), 1)
        self.assertEqual(post_ctx["peer_submissions"][0]["primary_label"], "Support Request")

    def test_qa_decisions_correction_versioning_and_language_review_flow(self):
        gid, eid = self._seed_guideline_and_example()
        ann1_id = qs.save_annotation(
            eid,
            "Annotator Alpha",
            "Feedback",
            {},
            "Initial tag",
            "please status check karein",
            False,
            [],
            gid,
            "complete",
        )

        # Self-approval / self-review blocked.
        with self.assertRaises(ValueError):
            human_qa.submit_qa_decision("quality_annotation", ann1_id, "ANNOTATOR ALPHA", "Approved")

        # Assign and request correction with canonical taxonomy and severity.
        asg_id = human_qa.assign_review("quality_annotation", ann1_id, "QA Lead", assigned_by="ops")
        human_qa.start_review(asg_id, "QA Lead")
        human_qa.submit_qa_decision(
            "quality_annotation",
            ann1_id,
            "QA Lead",
            "Correction Requested",
            error_categories=["incorrect label"],
            severity="major",
            comments="User explicitly asks for status check, not general feedback.",
            decision_reason="Change primary label to Support Request.",
            assignment_id=asg_id,
        )

        detail1 = human_qa.get_review_detail("quality_annotation", ann1_id)
        self.assertEqual(detail1["record"]["review_workflow_status"], "Correction Requested")
        self.assertEqual(detail1["assignments"][0]["review_status"], "Correction Requested")
        self.assertEqual(detail1["qa_history"][0]["error_categories"], ["incorrect_label"])

        # Another user cannot submit a correction on behalf of Annotator Alpha.
        with self.assertRaises(ValueError):
            human_qa.submit_correction(
                "quality_annotation",
                ann1_id,
                "QA Lead",
                "Trying to edit original author's label",
                primary_label="Support Request",
            )

        # Controlled correction creates v2 preserving v1 intact.
        ann2_id = human_qa.submit_correction(
            "quality_annotation",
            ann1_id,
            "Annotator Alpha",
            "Updated label to Support Request per QA Lead guidance.",
            primary_label="Support Request",
            notes="Revised per QA feedback.",
        )
        self.assertNotEqual(ann1_id, ann2_id)
        hist = qs.annotation_history(eid)
        by_id = {int(r["id"]): r for r in hist}
        self.assertEqual(by_id[ann1_id]["primary_label"], "Feedback")
        self.assertEqual(by_id[ann1_id]["version"], 1)
        self.assertEqual(by_id[ann2_id]["primary_label"], "Support Request")
        self.assertEqual(by_id[ann2_id]["version"], 2)
        self.assertEqual(by_id[ann2_id]["correction_of"], ann1_id)
        self.assertEqual(by_id[ann2_id]["review_workflow_status"], "Resubmitted")
        self.assertIn("QA Lead guidance", by_id[ann2_id]["correction_reason"])

        # QA Lead approves v2.
        human_qa.submit_qa_decision(
            "quality_annotation",
            ann2_id,
            "QA Lead",
            "Approved",
            comments="Verified revised label against guideline.",
        )
        self.assertEqual(
            human_qa.get_review_detail("quality_annotation", ann2_id)["record"]["review_workflow_status"],
            "Approved",
        )

        # Language review rejection + correction + escalation flow.
        scores = {k: 4 for k in ls.DIMENSIONS}
        lr1 = ls.save(
            ls.DIRECTIONS[2],
            ls.STYLES[2],
            "Please share your receipt number.",
            "Apna raseed number bhejein please.",
            "",
            scores,
            ["code_switching_error"],
            {"grammatical_correctness": "Minor script shift."},
            "Acceptable draft translation.",
            "Lang Annotator",
            example_id=eid,
            guideline_id=gid,
            status="complete",
        )
        human_qa.submit_qa_decision(
            "language_review",
            lr1,
            "QA Lead",
            "Rejected",
            error_categories=["translation_error"],
            severity="minor",
            comments="Prefer receipt over raseed in Conversational Hinglish.",
        )
        lr2 = human_qa.submit_correction(
            "language_review",
            lr1,
            "Lang Annotator",
            "Used natural Hinglish vocabulary.",
            corrected_text="Please apna receipt number share karein.",
            rationale="Corrected per QA rejection note.",
        )
        human_qa.submit_qa_decision(
            "language_review",
            lr2,
            "QA Lead",
            "Adjudication Required",
            error_categories=["guideline_violation"],
            severity="minor",
            comments="Needs senior style adjudication.",
        )
        lr2_detail = human_qa.get_review_detail("language_review", lr2)
        self.assertEqual(lr2_detail["record"]["review_workflow_status"], "Adjudication Required")
        self.assertEqual(len(lr2_detail["version_history"]), 2)
        self.assertEqual(lr2_detail["version_history"][0]["correction_of"], lr1)

    def test_formal_adjudication_outcomes_preserve_originals(self):
        gid, eid = self._seed_guideline_and_example()
        ann_a = qs.save_annotation(
            eid, "Annotator A", "Support Request", {}, "Notes A", "Evidence A", False, [], gid, "complete"
        )
        ann_b = human_qa.submit_independent_annotation(
            eid, "Annotator B", "Billing Inquiry", {}, "Notes B", "Evidence B", False, [], gid
        )

        # Self-adjudication blocked.
        with self.assertRaises(ValueError):
            human_qa.submit_adjudication(
                eid, ann_a, ann_b, "annotator b", "accepted_a", "Cannot adjudicate own work."
            )

        candidates = human_qa.list_adjudication_candidates(include_demo=False)
        self.assertEqual(len(candidates), 1)
        self.assertTrue(candidates[0]["disagreed"])

        # Test accepted_a, both_rejected, escalated, new_adjudicated_annotation.
        j1 = human_qa.submit_adjudication(
            eid,
            ann_a,
            ann_b,
            "Senior Adjudicator",
            "accepted_a",
            "Order dispatch question matches Support Request.",
            error_categories=["incorrect_label"],
            error_attribution={"incorrect_annotator": "Annotator B"},
        )
        j2 = human_qa.submit_adjudication(
            eid, ann_a, ann_b, "Senior Adjudicator", "both_rejected", "Example needs re-annotation under updated rubric."
        )
        j3 = human_qa.submit_adjudication(
            eid, ann_a, ann_b, "Senior Adjudicator", "escalated", "Escalate to policy committee."
        )
        j4 = human_qa.submit_adjudication(
            eid,
            ann_a,
            ann_b,
            "Senior Adjudicator",
            "accepted_b",
            "Alternative interpretation adopted after review.",
        )
        j5 = human_qa.submit_adjudication(
            eid,
            ann_a,
            ann_b,
            "Senior Adjudicator",
            "new_adjudicated_annotation",
            "Combined reference label established.",
            final_label="Feedback",
            final_labels={"consensus": True},
        )
        self.assertEqual(len({j1, j2, j3, j4, j5}), 5)

        adjs = {int(r["id"]): r for r in qs.adjudication_history()}
        self.assertEqual(adjs[j1]["outcome"], "accepted_a")
        self.assertEqual(adjs[j1]["final_label"], "Support Request")
        self.assertEqual(adjs[j2]["outcome"], "both_rejected")
        self.assertEqual(adjs[j3]["outcome"], "escalated")
        self.assertEqual(adjs[j3]["adjudication_status"], "escalated")
        self.assertEqual(adjs[j4]["outcome"], "accepted_b")
        self.assertEqual(adjs[j4]["final_label"], "Billing Inquiry")
        self.assertEqual(adjs[j5]["outcome"], "new_adjudicated_annotation")
        self.assertEqual(adjs[j5]["final_label"], "Feedback")

        # Both original annotations remain completely preserved.
        hist = {int(r["id"]): r for r in qs.annotation_history(eid)}
        self.assertEqual(hist[ann_a]["primary_label"], "Support Request")
        self.assertEqual(hist[ann_b]["primary_label"], "Billing Inquiry")

    def test_human_qa_metrics_and_demo_ai_isolation(self):
        # Clean workspace should never fabricate turnaround or resubmission rates.
        empty_metrics = human_qa.human_qa_metrics(include_demo=False)
        self.assertEqual(empty_metrics["total_annotations_submitted"], 0)
        self.assertIsNone(empty_metrics["avg_review_turnaround_hours"])
        self.assertIsNone(empty_metrics["correction_resubmission_rate"])

        # Synthetic demo import + synthetic demo annotation + AI suggestion record + automated finding.
        qs.import_demo_dataset()
        demo_ex = qs.examples(include_demo=True)[0]
        qs.save_annotation(
            demo_ex["id"], "Demo Reviewer", "Positive", {}, "Demo note", "Demo evidence", False, [], None, "complete"
        )
        gid, real_eid = self._seed_guideline_and_example()
        # AI-suggested annotation must NOT count in human QA metrics or IAA.
        qs.save_annotation(
            real_eid,
            "AI Suggester",
            "Feedback",
            {},
            "Auto suggestion",
            "evidence",
            False,
            [],
            gid,
            "complete",
            source_origin="ai_suggestion",
        )
        # Automated dataset QA finding stays separate from human QA counts.
        ds = dataset_qa.import_dataset(
            "input_text,language\n\"Hello world नमस्ते\",Hindi\n".encode("utf-8"),
            "qa_iso.csv",
            "curator",
            dataset_name="Isolation DS",
        )
        dataset_qa.run_dataset_qa(ds["dataset_id"])

        isolated = human_qa.human_qa_metrics(include_demo=False)
        self.assertEqual(isolated["total_annotations_submitted"], 0)
        self.assertGreaterEqual(isolated["separate_automated_findings_count"], 1)
        self.assertTrue(isolated["ai_suggestions_excluded"])
        self.assertTrue(isolated["automated_qa_findings_excluded"])

        # Real human annotations + QA decisions + resubmission + turnaround.
        a1 = qs.save_annotation(
            real_eid, "Human One", "Support Request", {}, "Notes", "Evidence", False, [], gid, "complete"
        )
        a2 = human_qa.submit_independent_annotation(
            real_eid, "Human Two", "Billing Inquiry", {}, "Notes 2", "Evidence 2", False, [], gid
        )
        asg_id = human_qa.assign_review("quality_annotation", a1, "QA Reviewer X", assigned_by="ops")
        human_qa.submit_qa_decision(
            "quality_annotation",
            a1,
            "QA Reviewer X",
            "Correction Requested",
            comments="Fix category",
            assignment_id=asg_id,
        )
        a1_v2 = human_qa.submit_correction(
            "quality_annotation", a1, "Human One", "Fixed per QA", primary_label="Billing Inquiry"
        )
        human_qa.submit_qa_decision("quality_annotation", a1_v2, "QA Reviewer X", "Approved", comments="Approved")
        human_qa.submit_adjudication(real_eid, a1_v2, a2, "Adj Z", "accepted_a", "Agreed after correction.")

        metrics = human_qa.human_qa_metrics(include_demo=False)
        self.assertEqual(metrics["total_annotations_submitted"], 3)
        self.assertEqual(metrics["approved_annotations"], 1)
        self.assertEqual(metrics["correction_requests"], 1)
        self.assertEqual(metrics["qa_decision_events"], 2)
        self.assertEqual(metrics["adjudication_records_count"], 1)
        self.assertEqual(metrics["flagged_for_correction_count"], 1)
        self.assertEqual(metrics["resubmitted_after_flag_count"], 1)
        self.assertEqual(metrics["correction_resubmission_rate"], 1.0)
        self.assertIsNotNone(metrics["avg_review_turnaround_hours"])
        reviewers = {r["reviewer"]: r for r in metrics["reviewer_workload"]}
        self.assertEqual(reviewers["QA Reviewer X"]["qa_decisions_made"], 2)
        self.assertEqual(reviewers["Human Two"]["independent_annotations_submitted"], 1)
        self.assertEqual(reviewers["Adj Z"]["adjudications_completed"], 1)

    def test_streamlit_blind_review_and_human_qa_views(self):
        gid, eid = self._seed_guideline_and_example()
        qs.save_annotation(
            eid,
            "Primary Author",
            "HIDDEN_FIRST_LABEL_999",
            {},
            "HIDDEN_FIRST_RATIONALE_999",
            "HIDDEN_FIRST_EVIDENCE_999",
            False,
            [],
            gid,
            "complete",
            strict_guideline=False,
        )

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
        at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["Annotation Quality Studio"]).run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        # Existing 5 top-level tabs preserved verbatim.
        self.assertEqual(
            [t.label for t in at.tabs],
            ["Examples & annotations", "Guidelines", "Agreement & adjudication", "Dataset import", "Dataset library & QA"],
        )

        # Switch sidebar Reviewer label to Reviewer Two and open Independent blind review.
        at.sidebar.text_input[0].set_value("Reviewer Two")
        at.segmented_control[0].set_value("Independent blind review").run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])

        visible_text = " ".join(
            [el.value for el in at.info]
            + [el.value for el in at.markdown]
            + [el.value for el in at.text]
        )
        self.assertNotIn("HIDDEN_FIRST_LABEL_999", visible_text)
        self.assertNotIn("HIDDEN_FIRST_RATIONALE_999", visible_text)
        self.assertNotIn("HIDDEN_FIRST_EVIDENCE_999", visible_text)

        # Open Human QA review queue and Human QA metrics without exceptions.
        at.segmented_control[0].set_value("Human QA review queue").run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        at.segmented_control[0].set_value("Human QA metrics").run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])

        # Open Quality Dashboard and confirm Human QA metrics section renders cleanly.
        at.switch_page(workspace_pages.ROUTE_TO_PAGE_PATH["Quality Dashboard"]).run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])


if __name__ == "__main__":
    unittest.main()
