"""A decision and its outcome must belong to the same evaluation split.

`split` is required on every premise event, so a stream can silently mix a
`development` decision with a `shadow` outcome. The engine then learns from
feedback the decision never made, which is exactly the leakage the split field
exists to prevent. These checks pin that the pairing is enforced and atomic.
"""

import unittest

from causal_router.engine import Engine

from test_engine import candidate, decision, outcome, policy


class SplitIsolationTests(unittest.TestCase):
    def make(self):
        engine = Engine(policy())
        engine.apply(candidate())
        return engine

    def assert_rejected_without_mutation(self, engine, event):
        before = engine.summary()
        with self.assertRaises(ValueError):
            engine.apply(event)
        self.assertEqual(engine.summary(), before)

    def test_shadow_outcome_cannot_train_a_development_decision(self):
        engine = self.make()
        engine.apply(decision())
        mismatched = outcome()
        mismatched["split"] = "development"
        self.assert_rejected_without_mutation(engine, mismatched)
        self.assertEqual(engine.summary()["metrics"]["settled"], 0)

    def test_development_outcome_cannot_train_a_shadow_decision(self):
        engine = self.make()
        shadow_decision = decision()
        shadow_decision["split"] = "development"
        engine.apply(shadow_decision)
        mismatched = outcome()
        mismatched["split"] = "shadow"
        mismatched["decision_id"] = shadow_decision["id"]
        mismatched["id"] = "o-mismatch"
        self.assert_rejected_without_mutation(engine, mismatched)

    def test_matching_split_still_learns(self):
        engine = self.make()
        engine.apply(decision())
        self.assertEqual(engine.apply(outcome())["learned"], 1)

    def test_mixed_split_stream_cannot_learn_from_the_wrong_decision(self):
        engine = self.make()
        engine.apply(decision())
        other = outcome()
        other["split"] = "development"
        other["id"] = "o-other"
        with self.assertRaises(ValueError):
            engine.apply(other)
        # The rejected outcome must not have consumed the decision either.
        self.assertEqual(engine.apply(outcome())["learned"], 1)


if __name__ == "__main__":
    unittest.main()
