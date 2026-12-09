"""Métodos de búsqueda de raíces: Bisección y Newton-Raphson híbrido."""


def bisection(g, a, b, tol=1e-4, max_iter=50):
    """Acota y aproxima una raíz en [a, b] donde g(a)*g(b) <= 0."""
    fa = g(a)
    fb = g(b)
    if fa * fb > 0:
        raise ValueError("No existe cambio de signo en el intervalo [a, b].")
    for k in range(max_iter):
        m = 0.5 * (a + b)
        fm = g(m)
        if abs(fm) < tol or 0.5 * (b - a) < tol:
            return m, k + 1
        if fa * fm <= 0:
            b = m
            fb = fm
        else:
            a = m
            fa = fm
    return 0.5 * (a + b), max_iter


def newton_raphson(g, dg, x0, tol=1e-10, max_iter=30):
    """Refina la raíz usando Newton-Raphson con historial de iteraciones."""
    x = float(x0)
    history = []
    for k in range(max_iter):
        fx = g(x)
        dfx = dg(x)
        history.append((k, x, fx, dfx))
        if abs(fx) < tol:
            return x, history
        if abs(dfx) < 1e-14:
            raise ZeroDivisionError("Derivada cercana a cero en Newton-Raphson.")
        x_next = x - fx / dfx
        if abs(x_next - x) < tol and abs(g(x_next)) < tol:
            history.append((k + 1, x_next, g(x_next), dg(x_next)))
            return x_next, history
        x = x_next
    return x, history


def find_first_crossing(spline_T, t_start, t_end, T_crit, scan_steps=200):
    """Encuentra el primer instante t* en [t_start, t_end] donde T(t*) = T_crit."""
    g = lambda t: spline_T.evaluate(t) - T_crit
    dg = lambda t: spline_T.derivative(t)

    dt = (t_end - t_start) / scan_steps
    t_prev = t_start
    g_prev = g(t_prev)
    for step in range(1, scan_steps + 1):
        t_curr = t_start + step * dt
        g_curr = g(t_curr)
        if g_prev * g_curr <= 0:
            t_b, _ = bisection(g, t_prev, t_curr, tol=1e-2)
            t_root, history = newton_raphson(g, dg, t_b, tol=1e-10)
            return t_root, history
        t_prev, g_prev = t_curr, g_curr
    return None, []
