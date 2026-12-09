"""Módulo de interpolación mediante Splines Cúbicos Naturales (Algoritmo de Thomas)."""
import numpy as np


class NaturalCubicSpline:
    """Construye y evalúa un spline cúbico natural C^2 en O(n)."""

    def __init__(self, x, y):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        if len(self.x) != len(self.y) or len(self.x) < 3:
            raise ValueError("Se requieren al menos 3 puntos (x, y) de igual longitud.")
        if np.any(np.diff(self.x) <= 0):
            raise ValueError("Los nodos x deben estar ordenados estrictamente en forma creciente.")
        self.n = len(self.x) - 1
        self.h = np.diff(self.x)
        self.M = self._solve_tridiagonal()

    def _solve_tridiagonal(self):
        """Resuelve el sistema tridiagonal para las segundas derivadas M_i con Thomas."""
        n = self.n
        h = self.h
        y = self.y
        M = np.zeros(n + 1, dtype=float)
        if n == 1:
            return M

        m_size = n - 1
        a = np.zeros(m_size)
        b = np.zeros(m_size)
        c = np.zeros(m_size)
        d = np.zeros(m_size)

        for i in range(1, n):
            idx = i - 1
            a[idx] = h[i - 1]
            b[idx] = 2.0 * (h[i - 1] + h[i])
            c[idx] = h[i]
            d[idx] = 6.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])

        # Eliminación hacia adelante (Algoritmo de Thomas)
        for i in range(1, m_size):
            w = a[i] / b[i - 1]
            b[i] -= w * c[i - 1]
            d[i] -= w * d[i - 1]

        # Sustitución hacia atrás
        x_sol = np.zeros(m_size)
        x_sol[-1] = d[-1] / b[-1]
        for i in range(m_size - 2, -1, -1):
            x_sol[i] = (d[i] - c[i] * x_sol[i + 1]) / b[i]

        M[1:n] = x_sol
        return M

    def _find_segment(self, t):
        if t <= self.x[0]:
            return 0
        if t >= self.x[-1]:
            return self.n - 1
        i = int(np.searchsorted(self.x, t) - 1)
        return max(0, min(i, self.n - 1))

    def evaluate(self, t):
        """Evalúa S(t) para un escalar o arreglo."""
        if np.ndim(t) > 0:
            return np.array([self.evaluate(float(val)) for val in t])
        t = float(t)
        i = self._find_segment(t)
        dx = t - self.x[i]
        hi = self.h[i]
        ai = self.y[i]
        bi = (self.y[i + 1] - self.y[i]) / hi - (hi / 6.0) * (2.0 * self.M[i] + self.M[i + 1])
        ci = self.M[i] / 2.0
        di = (self.M[i + 1] - self.M[i]) / (6.0 * hi)
        return ai + bi * dx + ci * dx**2 + di * dx**3

    def derivative(self, t):
        """Evalúa S'(t) analíticamente."""
        t = float(t)
        i = self._find_segment(t)
        dx = t - self.x[i]
        hi = self.h[i]
        bi = (self.y[i + 1] - self.y[i]) / hi - (hi / 6.0) * (2.0 * self.M[i] + self.M[i + 1])
        ci = self.M[i] / 2.0
        di = (self.M[i + 1] - self.M[i]) / (6.0 * hi)
        return bi + 2.0 * ci * dx + 3.0 * di * dx**2
