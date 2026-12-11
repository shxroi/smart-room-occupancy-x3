import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.sensor_characteristics import characterize_sensors, fitness_components, modality_masks
from src.room_visualization import room_figure


class SensorRevisionTests(unittest.TestCase):
    def bundle(self):
        rng = np.random.default_rng(10)
        y = np.repeat(np.arange(4), 100)
        frame = pd.DataFrame({"S1_Temp": 25 - y + rng.normal(0, .03, len(y)),
                              "S1_Light": 10 + y * 100 + rng.normal(0, 1, len(y)),
                              "S5_CO2_Slope": np.full(len(y), 2.0),
                              "S6_PIR": (y > 0).astype(float)})
        return {"features": list(frame), "tr_df": frame, "y_tr": y}

    def test_different_types_and_decreasing_signal(self):
        result = characterize_sensors(self.bundle())
        rows = {r["feature"]: r for r in result["rows"]}
        self.assertGreater(rows["S1_Temp"]["relevance"], .8)
        self.assertEqual(rows["S6_PIR"]["estimator"], "discrete")
        self.assertEqual(rows["S5_CO2_Slope"]["relevance"], 0)

    def test_units_and_heldout_data_do_not_change_scores(self):
        bundle = self.bundle()
        before = characterize_sensors(bundle)
        bundle["tr_df"]["S1_Temp"] += 273.15
        bundle["te_df"] = pd.DataFrame({"unrelated": [999]})
        after = characterize_sensors(bundle)
        np.testing.assert_allclose(before["scores"], after["scores"], atol=1e-8)
        np.testing.assert_allclose(before["redundancy"], after["redundancy"])

    def test_redundant_pairs_penalized_and_singleton_safe(self):
        params = {"lam": .02, "beta": .01, "gamma": .03}
        duplicate = fitness_components([1, 1], .9, params, [1, 1], [[0, 1], [1, 0]])
        independent = fitness_components([1, 1], .9, params, [1, 1], [[0, 0], [0, 0]])
        self.assertAlmostEqual(independent["fitness"] - duplicate["fitness"], .03)
        self.assertEqual(fitness_components([1, 0], .9, params, [1, 1], [[0, 1], [1, 0]])["redundancy_penalty"], 0)
        with self.assertRaises(ValueError):
            fitness_components([0, 0], .9, params)

    def test_modality_masks_partition_channels(self):
        features = self.bundle()["features"]
        masks = modality_masks(features)
        np.testing.assert_array_equal(sum(masks.values()), np.ones(len(features)))

    def test_revision_selects_using_validation_and_retains_comparisons(self):
        from src.ga_selector import run_ga_revision
        bundle = self.bundle()
        cfg = {"pop": 4, "gens": 2, "patience": 2, "runs": 1, "epochs": 1}
        # No neural training needed to verify objective selection and wiring.
        with patch("src.ga_selector._validation_evaluator", return_value=lambda mask: .8 + .01 * mask[0]):
            summary, variants, revision = run_ga_revision(bundle, cfg)
        self.assertEqual(revision["deployed_variant"], variants[-1][0])
        self.assertEqual(summary, variants[-1][2])
        self.assertEqual(len(revision["objective_trials"]), 5)
        self.assertEqual(revision["base_val_f1"], max(r["val_f1"] for r in revision["objective_trials"]))

    def test_room_serializes_at_all_occupancies(self):
        for n in range(4):
            fig = room_figure({"S1_Temp": 25.5, "S5_CO2": 600, "S6_PIR": 0}, "S1_Temp", ["S1_Temp"],
                              {"pred_class": n, "hvac": {"label": "Low", "score": 30}})
            self.assertIn("25.5", fig.to_json())
            self.assertIn(f"Predicted: {n}", fig.layout.title.text)


if __name__ == "__main__":
    unittest.main()
