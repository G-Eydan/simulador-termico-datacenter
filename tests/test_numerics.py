"""Pruebas unitarias de verificación matemática (Splines, RK4 y Raíces)."""
import unittest
import numpy as np
from src.numerics.splines import NaturalCubicSpline
from src.numerics.rk4_solver import solve_rk4
from src.models.thermal_model import DataCenterThermalModel


class TestNumerics(unittest.TestCase):
    def test_spline_interpolation_exact_at_nodes(self):
        x = [0, 3, 6, 9, 12]
        y = [10, 15, 12, 20, 18]
        sp = NaturalCubicSpline(x, y)
        for xi, yi in zip(x, y):
            self.assertAlmostEqual(sp.evaluate(xi), yi, places=10)

    def test_rk4_fourth_order_convergence(self):
        # dy/dt = -y, y(0) = 1 -> exacta: exp(-1)
        exact = np.exp(-1.0)
        _, y1 = solve_rk4(lambda t, y: -y, 0.0, 1.0, 1.0, 0.1)
        _, y2 = solve_rk4(lambda t, y: -y, 0.0, 1.0, 1.0, 0.05)
        err1 = abs(y1[-1] - exact)
        err2 = abs(y2[-1] - exact)
        ratio = err1 / err2
        self.assertGreater(ratio, 15.0)
        self.assertLess(ratio, 17.0)

    def test_thermal_model_critical_root(self):
        t_pts = [0, 3, 6, 9, 12, 15, 18, 21, 24]
        Q_pts = [65.0, 62.0, 68.0, 92.0, 115.0, 118.0, 105.0, 88.0, 70.0]
        Tamb_pts = [11.0, 9.5, 10.0, 16.0, 21.0, 22.5, 18.0, 14.0, 12.0]
        model = DataCenterThermalModel()
        res = model.simulate(t_pts, Q_pts, Tamb_pts, h=0.05, fault=True, T_crit=32.0)
        self.assertIsNotNone(res["t_crit"])
        self.assertAlmostEqual(res["t_crit"], 14.26455, places=4)


if __name__ == "__main__":
    unittest.main()
