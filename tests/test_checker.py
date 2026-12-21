from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from checker import SUPPORTED, UNCERTAIN, UNSUPPORTED, check_answer, extract_claims, read_input
from semantic import NLIResult, RetrievedEvidence, SemanticModelError, check_answer_semantic


REFERENCE = """# Pilot status

The community garden pilot launched in March 2024 with 50 volunteers.

The project did not charge residents an entry fee. The council approved the pilot for one year.
"""


class FakeSemanticGrounder:
    """Controlled semantic backend: unit tests never load or download models."""

    def __init__(self, label: str = "entailment", retrieval_score: float = 0.90) -> None:
        self.label = label
        self.retrieval_score = retrieval_score

    def retrieve(self, claim, passages, top_k):
        return [RetrievedEvidence(passage, self.retrieval_score) for passage in passages[:top_k]]

    def infer_nli(self, claim, evidence):
        scores = {
            "entailment": (0.92, 0.04, 0.04),
            "contradiction": (0.03, 0.94, 0.03),
            "neutral": (0.10, 0.10, 0.80),
        }[self.label]
        return NLIResult(self.label, *scores)


class GroundedAnswerCheckerTests(unittest.TestCase):
    def test_fully_supported_claim_includes_actual_evidence(self) -> None:
        result = check_answer(REFERENCE, "The community garden pilot launched in March 2024.")[0]
        self.assertEqual(result.verdict, SUPPORTED)
        self.assertIn("launched in March 2024", result.evidence)
        self.assertIn(result.evidence, REFERENCE)
        self.assertTrue(result.reason)

    def test_conflicting_date_is_unsupported(self) -> None:
        result = check_answer(REFERENCE, "The community garden pilot launched in January 2024.")[0]
        self.assertEqual(result.verdict, UNSUPPORTED)
        self.assertIn("month", result.reason.lower())

    def test_conflicting_number_is_unsupported(self) -> None:
        result = check_answer(REFERENCE, "The community garden pilot had 75 volunteers.")[0]
        self.assertEqual(result.verdict, UNSUPPORTED)
        self.assertIn("number", result.reason.lower())

    def test_conflicting_negation_is_unsupported(self) -> None:
        result = check_answer(REFERENCE, "The project charged residents an entry fee.")[0]
        self.assertEqual(result.verdict, UNSUPPORTED)
        self.assertIn("negation", result.reason.lower())

    def test_uncertain_reference_does_not_support_definite_claim(self) -> None:
        result = check_answer(
            "The service may launch in June.", "The service will launch in June."
        )[0]
        self.assertEqual(result.verdict, UNCERTAIN)
        self.assertIn("uncertain", result.reason)

    def test_modal_may_is_not_misread_as_the_month(self) -> None:
        result = check_answer(
            "The service may launch in June.", "The service will launch in June."
        )[0]
        self.assertNotIn("month", result.reason.lower())

    def test_partially_supported_claim_is_uncertain(self) -> None:
        result = check_answer(
            REFERENCE, "The community garden pilot launched in March 2024 with local schools."
        )[0]
        self.assertEqual(result.verdict, UNCERTAIN)
        self.assertIn("does not establish", result.reason)

    def test_unrelated_claim_is_unsupported(self) -> None:
        result = check_answer(REFERENCE, "The pilot installed solar panels.")[0]
        self.assertEqual(result.verdict, UNSUPPORTED)

    def test_basic_compound_claims_are_split(self) -> None:
        claims = extract_claims(
            "The council approved the pilot and the project did not charge residents an entry fee."
        )
        self.assertEqual(len(claims), 2)
        results = check_answer(REFERENCE, "The council approved the pilot and the project did not charge residents an entry fee.")
        self.assertEqual([result.verdict for result in results], [SUPPORTED, SUPPORTED])

    def test_markdown_is_cleaned(self) -> None:
        result = check_answer(REFERENCE, "## Result\n\nThe **community garden pilot** launched in March 2024.")[0]
        self.assertEqual(result.verdict, SUPPORTED)

    def test_empty_answer_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "no checkable claims"):
            check_answer(REFERENCE, "   \n  ")

    def test_empty_and_missing_input_files_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            empty = folder / "empty.txt"
            empty.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "empty"):
                read_input(empty)
            with self.assertRaisesRegex(FileNotFoundError, "does not exist"):
                read_input(folder / "missing.txt")

    def test_unsupported_extension_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "reference.pdf"
            source.write_text("not a PDF", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Only"):
                read_input(source)

    def test_malformed_utf8_input_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "broken.txt"
            source.write_bytes(b"\xff\xfe\x00")
            with self.assertRaisesRegex(ValueError, "valid UTF-8"):
                read_input(source)

    def test_verdict_depends_on_reference_and_evidence_is_from_it(self) -> None:
        answer = "The community garden pilot launched in March 2024."
        alternate_reference = "The community garden pilot launched in March 2023."
        result = check_answer(alternate_reference, answer)[0]
        self.assertEqual(result.verdict, UNSUPPORTED)
        self.assertIn(result.evidence, alternate_reference)

    def test_mixed_location_and_employee_facts_are_uncertain(self) -> None:
        result = check_answer(
            "The company has offices in India and 50 employees in the USA.",
            "The company has 50 employees in India.",
        )[0]
        self.assertEqual(result.verdict, UNCERTAIN)
        self.assertIn("separate coordinated facts", result.reason)

    def test_direct_coordinated_claim_remains_supported(self) -> None:
        result = check_answer(
            "The product supports red and blue.", "The product supports red and blue."
        )[0]
        self.assertEqual(result.verdict, SUPPORTED)

    def test_mixed_people_and_department_facts_are_uncertain(self) -> None:
        result = check_answer(
            "Asha leads sales in India and Ben leads engineering in the USA.",
            "Asha leads engineering in the USA.",
        )[0]
        self.assertEqual(result.verdict, UNCERTAIN)

    def test_mixed_device_attribute_facts_are_uncertain(self) -> None:
        result = check_answer(
            "The Orion device is red in the warehouse and weighs 5 kilograms in the laboratory.",
            "The Orion device weighs 5 kilograms in the warehouse.",
        )[0]
        self.assertEqual(result.verdict, UNCERTAIN)

    def test_mixed_event_date_and_location_facts_are_uncertain(self) -> None:
        result = check_answer(
            "Training occurs in April in Delhi and certification occurs in May in Mumbai.",
            "Training occurs in May in Mumbai.",
        )[0]
        self.assertEqual(result.verdict, UNCERTAIN)

    def test_mixed_project_manager_and_location_facts_are_uncertain(self) -> None:
        result = check_answer(
            "Project Atlas is managed by Priya in London and Project Borealis is managed by Omar in Berlin.",
            "Project Atlas is managed by Omar in Berlin.",
        )[0]
        self.assertEqual(result.verdict, UNCERTAIN)

    def test_mixed_financial_attribute_facts_are_uncertain(self) -> None:
        result = check_answer(
            "The East division reported revenue of 10 million and the West division reported profit of 2 million.",
            "The East division reported profit of 2 million.",
        )[0]
        self.assertEqual(result.verdict, UNCERTAIN)

    def test_cli_json_output(self) -> None:
        root = Path(__file__).resolve().parents[1]
        command = [
            sys.executable, "cli.py", "--reference", "examples/reference.md", "--answer",
            "examples/supported_answer.txt", "--format", "json",
        ]
        completed = subprocess.run(command, cwd=root, capture_output=True, text=True, check=True)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload[0]["verdict"], SUPPORTED)
        self.assertIn("evidence", payload[0])

    def test_cli_missing_file_exits_with_error(self) -> None:
        root = Path(__file__).resolve().parents[1]
        completed = subprocess.run(
            [sys.executable, "cli.py", "--reference", "missing.txt", "--answer", "examples/supported_answer.txt"],
            cwd=root, capture_output=True, text=True,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("does not exist", completed.stderr)

    def test_fallback_result_identifies_fallback_mode(self) -> None:
        result = check_answer(REFERENCE, "The community garden pilot launched in March 2024.")[0]
        self.assertEqual(result.mode, "fallback")
        self.assertIsNone(result.entailment_score)

    def test_semantic_mode_supports_a_controlled_paraphrase(self) -> None:
        result = check_answer_semantic(
            "The firm employs 50 people.", "The company has 50 employees.", FakeSemanticGrounder()
        )[0]
        self.assertEqual(result.verdict, SUPPORTED)
        self.assertEqual(result.mode, "semantic")
        self.assertEqual(result.nli_label, "entailment")
        self.assertIsNotNone(result.retrieval_score)

    def test_semantic_mode_does_not_override_number_conflict(self) -> None:
        result = check_answer_semantic(
            "The company has 50 employees.", "The company has 500 employees.", FakeSemanticGrounder()
        )[0]
        self.assertEqual(result.verdict, UNSUPPORTED)
        self.assertIn("number", result.reason.lower())

    def test_semantic_mode_keeps_relationship_binding_guard(self) -> None:
        result = check_answer_semantic(
            "The company has offices in India and 50 employees in the USA.",
            "The company has 50 employees in India.",
            FakeSemanticGrounder(),
        )[0]
        self.assertEqual(result.verdict, UNCERTAIN)
        self.assertIn("coordinated facts", result.reason)

    def test_semantic_mode_returns_uncertain_for_neutral_nli(self) -> None:
        result = check_answer_semantic(
            "The firm employs 50 people.", "The company has 50 employees.",
            FakeSemanticGrounder(label="neutral"),
        )[0]
        self.assertEqual(result.verdict, UNCERTAIN)

    def test_semantic_mode_combines_retrieved_evidence(self) -> None:
        reference = "The pilot launched in March 2024.\n\nIt served 50 volunteers."
        result = check_answer_semantic(
            reference, "The pilot launched in March 2024 with 50 volunteers.",
            FakeSemanticGrounder(), top_k=2,
        )[0]
        self.assertEqual(result.verdict, SUPPORTED)
        self.assertEqual(result.evidence_id, "P1, P2")
        self.assertIn("50 volunteers", result.evidence)

    def test_semantic_inference_errors_are_propagated(self) -> None:
        class BrokenGrounder(FakeSemanticGrounder):
            def infer_nli(self, claim, evidence):
                raise SemanticModelError("controlled inference failure")

        with self.assertRaisesRegex(SemanticModelError, "controlled"):
            check_answer_semantic(REFERENCE, "The community garden pilot launched in March 2024.", BrokenGrounder())


if __name__ == "__main__":
    unittest.main()
