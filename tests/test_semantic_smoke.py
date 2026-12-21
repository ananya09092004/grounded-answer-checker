"""Optional real-model smoke test; skipped unless explicitly requested."""

from __future__ import annotations

import os
import unittest

from semantic import LocalSemanticGrounder, check_answer_semantic


@unittest.skipUnless(
    os.environ.get("RUN_SEMANTIC_SMOKE") == "1",
    "Set RUN_SEMANTIC_SMOKE=1 after installing requirements to load local models.",
)
class SemanticSmokeTests(unittest.TestCase):
    def test_local_models_retrieve_and_infer(self) -> None:
        grounder = LocalSemanticGrounder()
        result = check_answer_semantic(
            "The garden pilot launched in March 2024.",
            "The garden pilot launched in March 2024.",
            grounder,
        )[0]
        self.assertEqual(result.mode, "semantic")
        self.assertIn(result.nli_label, {"entailment", "neutral", "contradiction"})
