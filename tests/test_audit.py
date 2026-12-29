import unittest

import numpy as np
import pandas as pd

from cvap.__main__ import FIXTURES
from cvap.metrics import auc, cross_class_tie_rate, evaluate, response
from cvap.routing import DEFAULT, content_grid, measurements, route, sensitivity


class AuditTests(unittest.TestCase):
    def test_tie_handling(self):
        y = np.array([0, 1, 0, 1])
        z = np.array([1., 1., 0., 2.])
        self.assertEqual(cross_class_tie_rate(y, z), .25)
        self.assertEqual(auc(y, z), .875)
        self.assertEqual(auc(y, np.ones_like(z)), .5)

    def test_empty_retained_set(self):
        y = np.array([0, 1])
        z = np.array([-2., -1.])
        self.assertTrue(np.isnan(response(y, z, z, 0.)["asr"]))

    def test_response_counts(self):
        inputs = pd.read_csv(FIXTURES / "gate_inputs.csv")
        expected = {"FP-M": (1296, 1152, 13), "FP-H": (1944, 1944, 14),
                    "AVFF Audio-5.5": (576, 432, 10)}
        self.assertEqual(set(inputs.cell), set(expected))
        for case in inputs.to_dict("records"):
            summary = sensitivity(case)
            self.assertEqual(summary["settings"], 1944)
            self.assertEqual(summary["single_tests"], 14)
            self.assertEqual((summary["eligible"], summary["same_route"], summary["one_change"]),
                             expected[case["cell"]])

    def test_content_selection(self):
        means = pd.read_csv(FIXTURES / "visual_quality.csv")
        for tier, control, count in [("medium", "s10", 300), ("high", "s15", 240)]:
            table = content_grid(means, tier)
            self.assertEqual(len(table), 300)
            self.assertEqual(table.valid.sum(), count)
            self.assertEqual(set(table.selected_control.dropna()), {control})

    def test_transfer_and_validity(self):
        z = np.tile([-1., 1.], 12)
        frame = pd.DataFrame(dict(label=np.tile([0, 1], 12), clean_logit=z,
                                  probe_logit=-z, control_logit=z, counterfactual_logit=z))
        cal = frame.assign(probe_logit=z)
        out = evaluate(cal, frame)
        self.assertEqual(out["threshold"], 0.)
        self.assertEqual(out["probe_asr"], 1.)
        self.assertEqual(out["worst_auc"], 0.)
        measured = measurements(cal, frame, "test", valid=True, control_valid=True,
                                counterfactual_valid=True, auc_on_discovery=True)
        self.assertEqual(route(measured, DEFAULT)["route"], "E_dec+E_rank")
        for gate in ["valid", "control_valid", "counterfactual_valid"]:
            self.assertFalse(route({**measured, gate: False}, DEFAULT)["eligible"])


if __name__ == "__main__":
    unittest.main()
