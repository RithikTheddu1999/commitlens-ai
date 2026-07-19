import os
import sys
import unittest
from decimal import Decimal
from pathlib import Path

os.environ.setdefault("APP_MODE", "demo")
os.environ.setdefault("LLM_PROVIDER", "mock")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from commitlens_workflow import compare_numeric_outcome


class CommitLensWorkflowUnitTests(unittest.TestCase):
    def test_numeric_comparison_uses_decimal_values(self):
        result = compare_numeric_outcome(
            operator=">=",
            target_value=Decimal("200"),
            actual_value=Decimal("210"),
        )

        self.assertTrue(result["passed"])
        self.assertEqual(result["actual_to_target_ratio"], "1.0500")


if __name__ == "__main__":
    unittest.main()
