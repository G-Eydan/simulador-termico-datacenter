"""Modelo termodinámico transitorio de Data Center (capacitancia concentrada)."""
import numpy as np
from src.numerics.splines import NaturalCubicSpline
from src.numerics.rk4_solver import solve_rk4
from src.numerics.root_finding import find_first_crossing


class DataCenterThermalModel:
    """Pipeline completo: Splines -> RK4 -> Búsqueda de Raíces."""

    def __init__(self, C_th=25.0, UA=1.8, K_c=12.0, T_sup=18.0, T0=22.0):
        self.C_th = float(C_th)
        self.UA = float(UA)
        self.K_c = float(K_c)
        self.T_sup = float(T_sup)
        self.T0 = float(T0)

    def simulate(self, t_data, Q_data, Tamb_data, h=0.05, fault=False, t_fault=12.0, eta_min=0.25, T_crit=32.0):
        spline_Q = NaturalCubicSpline(t_data, Q_data)
        spline_Tamb = NaturalCubicSpline(t_data, Tamb_data)

        def eta(t):
            if not fault:
                return 1.0
            return 1.0 - (1.0 - eta_min) / (1.0 + np.exp(-(t - t_fault) / 0.15))

        def dTdt(t, T):
            Q_it = spline_Q.evaluate(t)
            T_amb = spline_Tamb.evaluate(t)
            Q_pas = self.UA * (T - T_amb)
            Q_hvac = eta(t) * self.K_c * max(0.0, T - self.T_sup)
            return (Q_it - Q_pas - Q_hvac) / self.C_th

        ts, Ts = solve_rk4(dTdt, t_data[0], t_data[-1], self.T0, h)
        spline_T = NaturalCubicSpline(ts, Ts)
        t_crit, nr_history = find_first_crossing(spline_T, ts[0], ts[-1], T_crit)

        return {
            "t": ts,
            "T": Ts,
            "Q_spline": spline_Q.evaluate(ts),
            "Tamb_spline": spline_Tamb.evaluate(ts),
            "T_max": float(np.max(Ts)),
            "t_at_Tmax": float(ts[np.argmax(Ts)]),
            "t_crit": t_crit,
            "nr_history": nr_history,
        }
