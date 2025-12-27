import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp


class ExactBeamSolution:
    """
    Точное решение уравнения балки:
        EI * u''''(x) = w(x)

    Граничные условия (жёстко закреплена слева, свободна справа):
        u(0)   = 0
        u'(0)  = 0
        u''(L) = 0
        u'''(L)= 0
    """

    def __init__(self, EI, L, w):
        self.EI = EI
        self.L = L
        self.w = w
        self.solution = None

    # -------------------------
    # Система ОДУ 1-го порядка
    # -------------------------
    def _ode(self, x, U):
        """
        U = [u, u', u'', u''']
        """
        u1, u2, u3, u4 = U
        return np.vstack((
            u2,
            u3,
            u4,
            self.w(x) / self.EI
        ))

    # -------------------------
    # Граничные условия
    # -------------------------
    def _bc(self, U0, UL):
        u0, du0, d2u0, d3u0 = U0
        uL, duL, d2uL, d3uL = UL
        return np.array([
            u0,        # u(0) = 0
            du0,       # u'(0) = 0
            d2uL,      # u''(L) = 0
            d3uL       # u'''(L) = 0
        ])

    # -------------------------
    # Решение задачи
    # -------------------------
    def solve(self, n_points=50):
        x = np.linspace(0, self.L, n_points)
        U_init = np.zeros((4, x.size))  # начальное приближение

        sol = solve_bvp(self._ode, self._bc, x, U_init)

        if not sol.success:
            raise RuntimeError("solve_bvp не сошёлся")

        self.solution = sol
        return sol

    # -------------------------
    # Доступ к решениям
    # -------------------------
    def u(self, x):
        self._check_solution()
        return self.solution.sol(x)[0]

    def du(self, x):
        self._check_solution()
        return self.solution.sol(x)[1]

    def d2u(self, x):
        self._check_solution()
        return self.solution.sol(x)[2]

    def d3u(self, x):
        self._check_solution()
        return self.solution.sol(x)[3]

    # -------------------------
    # Визуализация
    # -------------------------
    def plot(self, n_points=300):
        self._check_solution()
        x = np.linspace(0, self.L, n_points)
        u = self.u(x)

        plt.figure(figsize=(8, 5))
        plt.plot(x, u, label="Точное решение (solve_bvp)")
        plt.xlabel("x")
        plt.ylabel("u(x)")
        plt.title("Прогиб балки")
        plt.grid(True)
        plt.legend()
        plt.show()

    # -------------------------
    # Проверка
    # -------------------------
    def _check_solution(self):
        if self.solution is None:
            raise RuntimeError("Сначала вызови solve()")





EI = 1.0
L = 10

def w(x):
    return 1.0 + 0.5*x**5   # произвольная нагрузка

beam = ExactBeamSolution(EI, L, w)
beam.solve()

beam.plot()

# сравнение значений
x_test = 0.7
print("u(x)   =", beam.u(x_test))
print("u''(x) =", beam.d2u(x_test))
