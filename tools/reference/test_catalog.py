"""目录核对只使用清单与小型观测记录，不依赖私库。"""

import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import catalog
else:
    import catalog


INVENTORY = Path(__file__).resolve().parents[2] / "docs" / "算法迁移清单.csv"


class CatalogTest(unittest.TestCase):
    def test_scopes_and_missing_evidence(self):
        rows = catalog.read_inventory(INVENTORY)
        self.assertEqual(catalog.scope_counts(rows), {"目录": 257, "扩展": 15, "直达": 122})
        solver = "optimization:solver:MOEA/D"
        extra = "optimization:solver:NEW"
        direct = "direct:preprocess:outlier_iqr"
        result = catalog.compare(rows, {
            solver: {"evidence": "AlgorithmRegistry.get", "construction": "constructed"},
            extra: {"evidence": "AlgorithmRegistry.list_algorithms"},
            direct: {"evidence": "callable", "status": "resolved"},
        }, {"mamba_ssm": False})
        items = {item["id"]: item for item in result["items"]}
        self.assertEqual(items[solver]["registration"], "registered")
        self.assertEqual(items[solver]["execution"], "not_attempted")
        self.assertEqual(items[direct]["registration"], "not_applicable")
        self.assertEqual(items["direct:training:dual_input"]["status"], "not_attempted")
        self.assertEqual(items["time_series:forecasting:Mamba"]["differences"], ["registration_gate_closed"])
        self.assertEqual(items["time_series:forecasting:DLinear"]["status"], "unregistered")
        self.assertEqual([item["id"] for item in result["runtime_only"]], [extra])
        self.assertEqual(result["counts"]["registered"], 2)

    def test_failed_construction_is_not_missing_registration_or_execution(self):
        rows = catalog.read_inventory(INVENTORY)
        rocket = "time_series:classification:RocketClassifierAdapter"
        lstm = "time_series:soft_sensor:VanillaLSTM"
        dlinear = "time_series:forecasting:DLinear"
        samples = {
            rocket: {"evidence": "ModelRegistry.get"},
            dlinear: {"evidence": "build_time_series_model", "construction": "constructed"},
            lstm: {"evidence": "ModelRegistry.get_metadata", "aliases": ["wrong"]},
        }
        try:
            raise ModuleNotFoundError("confidential token /private/file", name="aeon")
        except ModuleNotFoundError as exc:
            catalog.record_failure(samples[rocket], "construction", exc)
        catalog.record_failure(samples[dlinear], "execution", ValueError("confidential"))
        result = catalog.compare(rows, samples, {})
        items = {item["id"]: item for item in result["items"]}
        self.assertEqual(items[rocket]["registration"], "registered")
        self.assertEqual(items[rocket]["status"], "construction_failed")
        self.assertEqual(items[rocket]["execution"], "not_attempted")
        self.assertEqual(items[rocket]["missing_dependency"], "aeon")
        self.assertEqual(items[dlinear]["status"], "execution_failed")
        self.assertEqual(items[dlinear]["construction"], "constructed")
        self.assertEqual(items[lstm]["differences"], ["alias_mismatch"])
        self.assertNotIn("confidential", json.dumps(result))
        self.assertNotIn("/private", json.dumps(result))

    def test_missing_and_new_dispatch_keys_are_not_hidden_by_callable_classes(self):
        rows = catalog.read_inventory(INVENTORY)
        observed = {}
        dispatch = {'samplers': {'new_sampler': 'New', 'ddim': 'WrongSampler'}, 'search': ['new_solver']}
        catalog.enumerate_direct(rows, observed, dispatch)
        report = catalog.compare(rows, observed, {})
        self.assertEqual({i['id'] for i in report['runtime_only']},
                         {'direct:sampler:new_sampler', 'direct:search:new_solver'})
        items = {item['id']: item for item in report['items']}
        self.assertIn('implementation_mismatch', items['direct:sampler:ddim']['differences'])
        for name in ('direct:sampler:ddpm', 'direct:search:moead'):
            self.assertIn('missing_from_dispatch', items[name]['differences'])
        for name in ('direct:sampler:pfg_ddpm', 'direct:search:keep_last'):
            self.assertNotIn(name, observed)

    def test_only_available_switches_are_exercised(self):
        profiles = dict(catalog.profiles({"statsmodels", "vmdpy", "torch_geometric", "torchcde"}))
        self.assertEqual(set(profiles), {"installed", "minimal", "torch_geometric", "statsmodels + vmdpy"})
        self.assertEqual(profiles["installed"], [])
        self.assertIn("vmdpy", profiles["minimal"])
        self.assertNotIn("vmdpy", profiles["statsmodels + vmdpy"])
        self.assertIn("torch_geometric", profiles["statsmodels + vmdpy"])
        self.assertNotIn("statsmodels", profiles["minimal"])
        self.assertEqual(list(catalog.profiles({"statsmodels"})), [("installed", []), ("minimal", [])])

    def test_script_anchors_do_not_execute_or_expose_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "external.py"
            script.write_text('raise RuntimeError("private")\nmodel = api.Runner()\n', encoding="utf-8")
            result = catalog.inspect_script(script, 2, "Runner")
            self.assertEqual(result["status"], "not_attempted")
            self.assertEqual(result["evidence"], "script_call")
            self.assertNotIn(str(script), str(result))
            self.assertNotIn("private", str(result))
            self.assertEqual(catalog.inspect_script(script, 1, "Runner")["status"], "source_mismatch")
            self.assertEqual(catalog.inspect_script(script, 2, "Other")["status"], "source_mismatch")


if __name__ == "__main__":
    unittest.main()
