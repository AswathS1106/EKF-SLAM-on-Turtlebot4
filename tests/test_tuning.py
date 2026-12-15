"""ROS-free tests for the parameter interface. Run from the package root."""
import ast
import unittest
from pathlib import Path
from dataclasses import asdict
import numpy as np
import yaml
from tb4_ekf_slam.EKF import EKFSLAM, EKF_DEFAULTS
from tb4_ekf_slam.feature_extraction import FParams
from tb4_ekf_slam.tuning import FEATURE_DEFAULTS, feature_kwargs, ekf_kwargs
from tb4_ekf_slam.layout import TRACK

# Locate the package independently of the current working directory.
ROOT = Path(__file__).resolve().parents[1]

# Load a configuration profile into a Python dictionary; no ROS node is created.
def read(mode):
    return yaml.safe_load((ROOT / 'config' / f'{mode}.yaml').read_text())

class TestTuning(unittest.TestCase):
    # Check that both profiles reproduce the original algorithm defaults and intended simulation/hardware differences.
    def test_profiles(self):
        for mode in ('sim', 'real'):
            data = read(mode)
            s = data['ekf_slam_node']['ros__parameters']
            d = data['track_driver']['ros__parameters']
            # Convert public names back to dataclass fields, then compare all resulting values against the defaults.
            self.assertEqual(asdict(FParams(**feature_kwargs(s))), asdict(FParams()))
            self.assertEqual(ekf_kwargs(s), EKF_DEFAULTS)
            self.assertEqual(s['q_rate'], [0.02, 0.02, 0.01])
            self.assertEqual(s['r_var'], [0.003, 0.005])
            self.assertEqual(s['use_sim_time'], mode == 'sim')
            self.assertEqual(s['show_truth'], mode == 'sim')
            self.assertEqual(d['waypoints'], [float(v) for xy in TRACK for v in xy])
            self.assertEqual(d['v_max'], 0.15)
            self.assertEqual(s['blind_from_deg'], -180.0 if mode == 'sim' else 0.0)

    # Parse Python source as an abstract syntax tree (AST) to find parameter declarations without importing ROS.
    def test_parameter_coverage(self):
        for filename, section, extra in [('slam_node.py', 'ekf_slam_node', set(FEATURE_DEFAULTS)|set(EKF_DEFAULTS)), ('track_driver.py', 'track_driver', set())]:
            tree = ast.parse((ROOT/'tb4_ekf_slam'/filename).read_text())
            # Collect literal d(...) declarations, dynamically declared defaults and the ROS clock parameter.
            declared = {n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'd' and isinstance(n.args[0], ast.Constant)} | extra | {'use_sim_time'}
            for mode in ('sim', 'real'):
                self.assertEqual(set(read(mode)[section]['ros__parameters']), declared)

    # Supply deliberately different values to prove that the adapter forwards overrides rather than silently using defaults.
    def test_overrides(self):
        s = read('sim')['ekf_slam_node']['ros__parameters']
        s.update(confirm_hits=7, gate_match=4.5, enable_blob=False, generic_min_points=6)
        e = EKFSLAM(np.diag(s['q_rate']), np.diag(s['r_var']), 0.01, **ekf_kwargs(s))
        self.assertEqual(e.confirm_hits, 7)
        self.assertEqual(e.gate_match, 4.5)
        self.assertFalse(FParams(**feature_kwargs(s)).enable_blob)
        self.assertEqual(FParams(**feature_kwargs(s)).min_points, 6)

    # Run identical motion with Q and 2Q: mean pose should be identical, while covariance should double for this initial condition.
    def test_q_used(self):
        a = EKFSLAM(np.diag([0.02,0.02,0.01]), np.diag([.003,.005]), .01)
        b = EKFSLAM(a.Q*2, a.R, .01)
        for e in (a,b): e.prediction_update(np.array([[.2],[.1]]), .1)
        np.testing.assert_allclose(b.mu, a.mu)
        np.testing.assert_allclose(b.sigma, a.sigma*2)

    # The EKF constructor must reject unrecognized keyword settings rather than quietly ignore mistakes.
    def test_unknown_ekf_setting(self):
        with self.assertRaises(ValueError):
            EKFSLAM(np.eye(3), np.eye(2), .1, nonsense=1)

if __name__ == '__main__': unittest.main()
