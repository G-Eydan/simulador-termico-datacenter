"""Motor de integración numérica Runge-Kutta de 4to Orden (RK4)."""
import numpy as np


def solve_rk4(f, t0, tf, y0, h):
    """Integra dy/dt = f(t, y) desde t0 hasta tf con paso constante h."""
    if h <= 0:
        raise ValueError("El tamaño de paso h debe ser estrictamente positivo.")
    if tf <= t0:
        raise ValueError("El tiempo final tf debe ser mayor que t0.")

    n_steps = int(np.round((tf - t0) / h))
    ts = np.linspace(t0, t0 + n_steps * h, n_steps + 1)
    ys = np.zeros(n_steps + 1, dtype=float)
    ys[0] = float(y0)

    for i in range(n_steps):
        t = ts[i]
        y = ys[i]
        k1 = f(t, y)
        k2 = f(t + 0.5 * h, y + 0.5 * h * k1)
        k3 = f(t + 0.5 * h, y + 0.5 * h * k2)
        k4 = f(t + h, y + h * k3)
        ys[i + 1] = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return ts, ys
