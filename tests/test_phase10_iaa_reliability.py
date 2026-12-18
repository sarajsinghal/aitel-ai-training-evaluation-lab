"""Phase 4B tests: Mathematically verified IAA calculations, eligibility rules, multi-rater & Hindi-English ordinal reliability."""
from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from aitel import (
    db,
    human_qa,
    iaa_reliability,
    language_studio,
    quality_studio,
    taxonomy,
    video_lab,
)


class Phase4BIAAReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.old_path = db.DB_PATH
        self.old_media = video_lab.MEDIA_ROOT
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        db.DB_PATH = root / "phase4b.db"
        video_lab.MEDIA_ROOT = root / "media"
        db.init_db()
        video_lab.init_video_db()

    def tearDown(self):
        db.DB_PATH = self.old_path
        video_lab.MEDIA_ROOT = self.old_media
        self.tmp.cleanup()

    def test_cohen_kappa_edge_cases_matrix_and_per_class_f1(self):
        # 1. Empty and single-pair return None kappa.
        empty = iaa_reliability.cohen_kappa_categorical([])
        self.assertEqual(empty["paired_examples"], 0)
        self.assertIsNone(empty["exact_agreement"])
        self.assertIsNone(empty["cohen_kappa"])

        single = iaa_reliability.cohen_kappa_categorical([("Support", "Support")])
        self.assertEqual(single["paired_examples"], 1)
        self.assertEqual(single["exact_agreement"], 1.0)
        self.assertIsNone(single["cohen_kappa"])

        # 2. Perfect agreement across >= 2 classes -> kappa = 1.0.
        perf = iaa_reliability.cohen_kappa_categorical(
            [("Support", "Support"), ("Support", "Support"), ("Billing", "Billing"), ("Billing", "Billing")]
        )
        self.assertEqual(perf["exact_agreement"], 1.0)
        self.assertEqual(perf["cohen_kappa"], 1.0)

        # 3. No observed agreement -> Po = 0, Pe = 0.5 => kappa = -1.0.
        no_obs = iaa_reliability.cohen_kappa_categorical([("A", "B"), ("B", "A")])
        self.assertEqual(no_obs["exact_agreement"], 0.0)
        self.assertEqual(no_obs["cohen_kappa"], -1.0)

        # 4. Zero expected disagreement (Pe = 1.0) -> undefined kappa (None).
        undef = iaa_reliability.cohen_kappa_categorical([("A", "A"), ("A", "A"), ("A", "A")])
        self.assertEqual(undef["exact_agreement"], 1.0)
        self.assertIsNone(undef["cohen_kappa"])
        self.assertIn("expected agreement is 1.0", undef["kappa_unavailable_reason"])

        # 5. Prevalence imbalance paradox: 80% agreement yet negative kappa (-0.1111).
        imbal = iaa_reliability.cohen_kappa_categorical(
            [("Yes", "Yes")] * 8 + [("Yes", "No"), ("No", "Yes")]
        )
        self.assertEqual(imbal["exact_agreement"], 0.8)
        self.assertAlmostEqual(imbal["cohen_kappa"], -0.1111, places=4)
        self.assertGreaterEqual(imbal["max_prevalence"], 0.8)

        # 6. Hand-verified asymmetric matrix + per-class Precision/Recall/F1 + missing label "C".
        pairs = [("A", "A")] * 5 + [("A", "B")] * 2 + [("B", "A")] * 1 + [("B", "B")] * 2
        res = iaa_reliability.cohen_kappa_categorical(pairs, labels=["A", "B", "C"])
        # Po = 7/10 = 0.7; Pe = 0.7*0.6 + 0.3*0.4 = 0.54; kappa = 0.16 / 0.46 = 0.3478
        self.assertEqual(res["exact_agreement"], 0.7)
        self.assertAlmostEqual(res["cohen_kappa"], 0.3478, places=4)
        cm = res["confusion_matrix"]
        self.assertEqual(cm["counts"]["A"]["A"], 5)
        self.assertEqual(cm["counts"]["A"]["B"], 2)
        self.assertEqual(cm["counts"]["B"]["A"], 1)
        self.assertEqual(cm["counts"]["B"]["B"], 2)
        self.assertAlmostEqual(cm["row_normalized"]["A"]["A"], round(5 / 7, 4), places=4)
        self.assertAlmostEqual(res["per_label"]["A"]["precision"], round(5 / 6, 4), places=4)
        self.assertAlmostEqual(res["per_label"]["A"]["recall"], round(5 / 7, 4), places=4)
        self.assertAlmostEqual(res["per_label"]["A"]["f1"], round(10 / 13, 4), places=4)
        self.assertAlmostEqual(res["per_label"]["B"]["precision"], 0.5, places=4)
        self.assertAlmostEqual(res["per_label"]["B"]["recall"], round(2 / 3, 4), places=4)
        self.assertAlmostEqual(res["per_label"]["B"]["f1"], round(4 / 7, 4), places=4)
        self.assertIsNone(res["per_label"]["C"]["precision"])
        self.assertEqual(res["per_label"]["C"]["total_support"], 0)
        self.assertEqual(res["most_frequent_disagreements"][0], {"label_a": "A", "label_b": "B", "count": 2})

    def test_linear_and_quadratic_weighted_kappa_and_fleiss(self):
        # Hand-verified 1..5 weighted kappas: [(1, 2), (3, 3), (5, 4)] -> lin=4/7, quad=0.8.
        ratings = [(1, 2), (3, 3), (5, 4)]
        lin = iaa_reliability.weighted_cohen_kappa(ratings, min_score=1, max_score=5, weight_scheme="linear")
        quad = iaa_reliability.weighted_cohen_kappa(ratings, min_score=1, max_score=5, weight_scheme="quadratic")
        self.assertAlmostEqual(lin["exact_agreement"], round(1 / 3, 4), places=4)
        self.assertEqual(lin["adjacent_agreement"], 1.0)
        self.assertAlmostEqual(lin["mae"], round(2 / 3, 4), places=4)
        self.assertAlmostEqual(lin["weighted_kappa"], round(4 / 7, 4), places=4)
        self.assertAlmostEqual(quad["weighted_kappa"], 0.8, places=4)

        # Fleiss' kappa with constant 3 raters across 4 items -> kappa = 1/3.
        fleiss = iaa_reliability.fleiss_kappa_multi_rater(
            [["A", "A", "A"], ["A", "B", "B"], ["B", "B", "B"], ["A", "A", "B"]]
        )
        self.assertEqual(fleiss["raters_per_item"], 3)
        self.assertAlmostEqual(fleiss["observed_agreement"], round(2 / 3, 4), places=4)
        self.assertAlmostEqual(fleiss["expected_agreement"], 0.5, places=4)
        self.assertAlmostEqual(fleiss["fleiss_kappa"], round(1 / 3, 4), places=4)

        # Variable rater count must NOT force invalid Fleiss calculation.
        var_fleiss = iaa_reliability.fleiss_kappa_multi_rater([["A", "A"], ["A", "B", "B"]])
        self.assertIsNone(var_fleiss["fleiss_kappa"])
        self.assertIn("Variable rater count", var_fleiss["unavailable_reason"])

    def test_error_set_binary_kappa_and_jaccard_similarity(self):
        sets = [
            ({"grammar_error", "code_switching_error"}, {"grammar_error"}),
            ({"code_switching_error"}, {"code_switching_error"}),
            (set(), set()),
            ({"meaning_distortion"}, {"grammar_error"}),
        ]
        # Jaccards: 0.5, 1.0, 1.0 (empty==empty), 0.0 -> all mean = 2.5/4 = 0.625; non-empty mean = 1.5/3 = 0.5
        res = iaa_reliability.error_set_agreement(sets)
        self.assertEqual(res["mean_jaccard"], 0.625)
        self.assertEqual(res["mean_jaccard_non_empty"], 0.5)
        self.assertEqual(res["exact_set_agreement"], 0.5)
        # grammar_error pairs: (yes,yes), (no,no), (no,no), (no,yes) -> agree 3/4, TP=1, TN=2, FP=1, FN=0
        # Po = 0.75, p_a=0.25, p_b=0.5 => Pe = 0.25*0.5 + 0.75*0.5 = 0.5 => bin_kappa = (0.75-0.5)/0.5 = 0.5
        self.assertEqual(res["per_category"]["grammar_error"]["binary_kappa"], 0.5)
        self.assertEqual(res["per_category"]["code_switching_error"]["binary_kappa"], 0.5)

    def test_eligibility_version_basis_multi_rater_and_isolation_end_to_end(self):
        g1 = quality_studio.create_guideline(
            "Guide v1",
            "Hindi-English code-switching",
            "Hinglish",
            "Classify support vs billing.",
            {"Support": "Help", "Billing": "Payment/refund", "=BadFormula": "Formula edge case"},
            [{"input": "Refund karo", "label": "Billing"}],
            "curator",
        )
        g2 = quality_studio.create_guideline(
            "Guide v2",
            "Hindi-English code-switching",
            "Hinglish",
            "Updated guide.",
            {"Support": "Help", "Billing": "Payment/refund"},
            [{"input": "Refund karo", "label": "Billing"}],
            "curator",
        )

        # Create 4 real examples + import demo dataset.
        quality_studio.import_demo_dataset()
        e1 = quality_studio.create_example("E1 refund", "Hindi-English code-switching", "Hinglish", "curator")
        e2 = quality_studio.create_example("E2 order", "Hindi-English code-switching", "Hinglish", "curator")
        e3 = quality_studio.create_example("E3 three raters", "Hindi-English code-switching", "Hinglish", "curator")
        e4 = quality_studio.create_example("E4 mismatched guide", "Hindi-English code-switching", "Hinglish", "curator")

        # e1: Ann A saves draft first (v1), then completes (v2, correction_of=v1) -> MUST still count as Ann A's initial_independent!
        quality_studio.save_annotation(e1, "Ann A", "DraftLabel", {}, "wip", "ev", False, [], g1, "draft")
        a1_init = quality_studio.save_annotation(e1, "Ann A", "Support", {}, "initial", "ev", False, ["grammar_error"], g1, "complete")
        b1 = human_qa.submit_independent_annotation(e1, "Ann B", "Billing", {}, "peer", "ev", False, ["grammar_error"], g1)

        # Later QA requests correction on a1_init, Ann A submits v3 ("Billing") -> approved!
        human_qa.submit_qa_decision("quality_annotation", a1_init, "QA Lead", "Correction Requested", comments="Switch to Billing")
        a1_corr = human_qa.submit_correction("quality_annotation", a1_init, "Ann A", "Corrected to Billing", primary_label="Billing")
        human_qa.submit_qa_decision("quality_annotation", a1_corr, "QA Lead", "Approved", comments="Approved")

        # AI suggestion & Adjudication on e1 must NEVER appear as extra raters.
        quality_studio.save_annotation(e1, "AI Helper", "Billing", {}, "ai", "ai ev", False, [], g1, "complete", source_origin="ai_suggestion")
        human_qa.submit_adjudication(e1, a1_init, b1, "Judge Z", "accepted_b", "Billing is right.")

        # e2: Ann A agrees with "=BadFormula" (tests CSV safety), Ann C rejected on e2 without resubmission.
        quality_studio.save_annotation(e2, "  ann   a ", "=BadFormula", {}, "init", "ev", False, [], g1, "complete")
        b2 = quality_studio.save_annotation(e2, "Ann B", "=BadFormula", {}, "peer", "ev", False, [], g1, "complete")
        c2 = quality_studio.save_annotation(e2, "Ann C", "Support", {}, "bad", "ev", False, [], g1, "complete")
        human_qa.submit_qa_decision("quality_annotation", c2, "QA Lead", "Rejected", comments="Invalid")

        # e3: 3 distinct raters (Ann A, Ann B, Ann C) all completed -> multi-rater!
        quality_studio.save_annotation(e3, "Ann A", "Support", {}, "n", "ev", False, [], g1, "complete")
        quality_studio.save_annotation(e3, "Ann B", "Support", {}, "n", "ev", False, [], g1, "complete")
        quality_studio.save_annotation(e3, "Ann C", "Billing", {}, "n", "ev", False, [], g1, "complete")

        # e4: mismatched guidelines (g1 vs g2) -> excluded.
        quality_studio.save_annotation(e4, "Ann A", "Billing", {}, "n", "ev", False, [], g1, "complete")
        quality_studio.save_annotation(e4, "Ann B", "Billing", {}, "n", "ev", False, [], g2, "complete")

        # initial_independent: on e1 Ann A = Support vs Ann B = Billing (disagreement);
        # on e2 c2 rejected so Ann A vs Ann B (=BadFormula agree); on e3 3 raters preserved!
        rep_init = iaa_reliability.categorical_iaa_report(version_basis="initial_independent")
        self.assertEqual(rep_init["diagnostics"]["total_real_examples"], 4)
        self.assertEqual(rep_init["diagnostics"]["eligible_paired_examples"], 2)  # e1, e2
        self.assertEqual(rep_init["diagnostics"]["multi_rater_examples"], 1)  # e3
        self.assertEqual(rep_init["diagnostics"]["excluded_ai_records"], 1)
        self.assertEqual(rep_init["diagnostics"]["excluded_draft_records"], 1)
        self.assertEqual(rep_init["diagnostics"]["excluded_rejected_records"], 1)
        self.assertEqual(rep_init["diagnostics"]["excluded_mismatched_guideline_examples"], 1)
        self.assertGreaterEqual(rep_init["diagnostics"]["excluded_demo_records"], 32)
        self.assertEqual(rep_init["overall"]["paired_examples"], 2)
        self.assertEqual(rep_init["overall"]["agreement_count"], 1)  # e2 only; e1 disagreed initially

        # Multi-rater variable k fallback (items have 2, 2, 3 raters -> 1+1+3 = 5 reviewer pairs, no item dropped!)
        mr_init = rep_init["overall"]["multi_rater"]
        self.assertIsNone(mr_init["fleiss_kappa"])  # variable rater count 2 vs 3
        self.assertEqual(mr_init["total_reviewer_pairs"], 5)
        self.assertIsNotNone(mr_init["mean_pairwise_agreement"])

        # latest_eligible: on e1 Ann A updated to Billing matching Ann B -> both e1 and e2 agree!
        rep_latest = iaa_reliability.categorical_iaa_report(version_basis="latest_eligible")
        self.assertEqual(rep_latest["overall"]["agreement_count"], 2)
        self.assertEqual(rep_latest["overall"]["exact_agreement"], 1.0)
        self.assertEqual(rep_latest["overall"]["cohen_kappa"], 1.0)

        # Reviewer-pair breakdown & self-reported disclaimer present.
        pairs_map = {(p["annotator_a"], p["annotator_b"]): p for p in rep_init["reviewer_pairs"]}
        self.assertIn(("Ann A", "Ann B"), pairs_map)
        self.assertEqual(pairs_map[("Ann A", "Ann B")]["shared_examples"], 3)  # e1, e2, e3
        self.assertIn("not authenticated", rep_init["identity_disclaimer"])

        # Formula-safe CSV / JSON / JSONL exports.
        csv_text = iaa_reliability.export_iaa_csv(rep_init)
        rows_csv = list(csv.DictReader(io.StringIO(csv_text)))
        self.assertGreaterEqual(len(rows_csv), 2)
        json_parsed = json.loads(iaa_reliability.export_iaa_json(rep_init))
        self.assertEqual(json_parsed["version_basis"], "initial_independent")
        jsonl_lines = [json.loads(line) for line in iaa_reliability.export_iaa_jsonl(rep_init).splitlines()]
        self.assertTrue(any(r["record_type"] == "categorical_summary" for r in jsonl_lines))

    def test_hindi_english_ordinal_weighted_iaa_and_formula_safety(self):
        g_lang = quality_studio.create_guideline(
            "Hinglish Rubric Guide",
            "Hindi-English code-switching",
            "Hindi-English",
            "Rate 1-5.",
            {"Acceptable": "Acceptable"},
            [{"input": "x", "label": "Acceptable"}],
            "curator",
        )
        ex1 = quality_studio.create_example("Text 1", "Hindi-English code-switching", "Hindi-English", "curator")
        scores_a = {k: 4 for k in language_studio.DIMENSIONS}
        scores_b = {k: 4 for k in language_studio.DIMENSIONS}
        scores_a["grammar"] = 2
        scores_b["grammar"] = 3

        # Pair 1: paired by example_id + guideline_id (with extra_scores).
        language_studio.save(
            language_studio.DIRECTIONS[2], language_studio.STYLES[2],
            "Source 1", "Candidate 1", "=SUM(1,2)", scores_a, ["Grammar"], {"grammar": "minor"},
            "Free text rationale A", "Eval A",
            metadata={"severity": "Minor", "extra_scores": {"terminology": 5}},
            example_id=ex1, guideline_id=g_lang, status="complete", source_origin="human",
        )
        language_studio.save(
            language_studio.DIRECTIONS[2], language_studio.STYLES[2],
            "Source 1", "Candidate 1", "Fixed", scores_b, ["Grammar", "Awkward phrasing"], {"grammar": "minor"},
            "Free text rationale B", "Eval B",
            metadata={"severity": "Major", "extra_scores": {"terminology": 4}},
            example_id=ex1, guideline_id=g_lang, status="complete", source_origin="human",
        )

        # Pair 2: standalone (example_id=None), paired by validated (direction, style, guideline_id, source, candidate) key.
        scores_a2 = {k: 5 for k in language_studio.DIMENSIONS}
        scores_b2 = {k: 4 for k in language_studio.DIMENSIONS}
        scores_a2["grammar"] = 5
        scores_b2["grammar"] = 5
        language_studio.save(
            language_studio.DIRECTIONS[0], language_studio.STYLES[0],
            "कृपया प्रतीक्षा करें", "Please wait", "", scores_a2, [], {"grammar": "good"},
            "Text rationale", "Eval A",
            metadata={"severity": "None (style difference only)"},
            guideline_id=g_lang, status="complete", source_origin="human",
        )
        language_studio.save(
            language_studio.DIRECTIONS[0], language_studio.STYLES[0],
            "  कृपया प्रतीक्षा करें ", "please wait", "", scores_b2, [], {"grammar": "good"},
            "Text rationale", "Eval B",
            metadata={"severity": "None (style difference only)"},
            guideline_id=g_lang, status="complete", source_origin="human",
        )
        # AI language review on same text must NEVER be included as human rater!
        language_studio.save(
            language_studio.DIRECTIONS[0], language_studio.STYLES[0],
            "कृपया प्रतीक्षा करें", "Please wait", "", scores_a2, [], {"grammar": "ai"},
            "AI rationale", "AI Eval",
            metadata={"severity": "Critical (meaning change)"},
            guideline_id=g_lang, status="complete", source_origin="ai_suggestion",
        )

        rep = iaa_reliability.language_review_iaa_report()
        self.assertEqual(rep["diagnostics"]["eligible_pairs"], 2)
        self.assertEqual(rep["diagnostics"]["excluded_ai_records"], 1)
        self.assertIn("rationale", rep["free_text_excluded"])
        self.assertIn("corrected_text", rep["free_text_excluded"])

        gram = rep["dimensions"]["grammar"]
        # Pairs on grammar: (2, 3), (5, 5) -> exact=0.5, adjacent=1.0, mae=0.5
        self.assertEqual(gram["paired_items"], 2)
        self.assertEqual(gram["exact_agreement"], 0.5)
        self.assertEqual(gram["adjacent_agreement"], 1.0)
        self.assertEqual(gram["mae"], 0.5)
        self.assertIsNotNone(gram["linear_weighted_kappa"])
        self.assertIsNotNone(gram["quadratic_weighted_kappa"])

        sev = rep["severity"]
        # Pairs on severity: (Minor=1, Major=2), (None=0, None=0) -> exact=0.5, adjacent=1.0, mae=0.5
        self.assertEqual(sev["paired_items"], 2)
        self.assertEqual(sev["exact_agreement"], 0.5)
        self.assertIsNotNone(sev["quadratic_weighted_kappa"])

        csv_out = iaa_reliability.export_iaa_csv(rep)
        self.assertIn("grammar", csv_out)
        self.assertIn("severity", csv_out)


if __name__ == "__main__":
    unittest.main()
