import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
from math import pi
from scipy.optimize import brentq

# -----------------------------
# Параметры задачи
# -----------------------------
EI = 1.0
L = 10.0
N_basis = 1

# -----------------------------
# Распределенная нагрузка
# -----------------------------
def w(x):
    return 1.0 + 0.5 * x**5

# -----------------------------
# Характеристическое уравнение
# cosh(kL)cos(kL) + 1 = 0
# -----------------------------
def char_eq(k):
    return np.cosh(k * L) * np.cos(k * L) + 1.0

# -----------------------------
# Поиск собственных чисел k_n
# -----------------------------
def compute_kn(n_roots):
    ks = []
    k_left = 1e-6
    step = np.pi / L

    while len(ks) < n_roots:
        k_right = k_left + step
        if char_eq(k_left) * char_eq(k_right) < 0:
            k_root = brentq(char_eq, k_left, k_right)
            ks.append(k_root)
        k_left = k_right

    return np.array(ks)

k_vals = compute_kn(N_basis)
print("Собственные числа k_n:", k_vals)

# -----------------------------
# Символьные переменные
# -----------------------------
x_sym = sp.symbols('x')

# -----------------------------
# Символьная базисная функция
# -----------------------------
def N_sym(m):
    k = k_vals[m]
    B = - (sp.cosh(k * L) + sp.cos(k * L)) / (sp.sinh(k * L) + sp.sin(k * L))
    return sp.cosh(k * x_sym) - sp.cos(k * x_sym) + B * (sp.sinh(k * x_sym) - sp.sin(k * x_sym))

# -----------------------------
# Четвертые производные базиса
# -----------------------------
N_deriv4_funcs = []
for m in range(N_basis):
    N_m = N_sym(m)
    d4N_m = sp.diff(N_m, x_sym, 4)
    d4N_m_func = sp.lambdify(x_sym, d4N_m, modules=['numpy'])
    N_deriv4_funcs.append(d4N_m_func)

# -----------------------------
# Числовая версия базиса
# -----------------------------
def N_num(m, x):
    k = k_vals[m]
    B = - (np.cosh(k * L) + np.cos(k * L)) / (np.sinh(k * L) + np.sin(k * L))
    return np.cosh(k * x) - np.cos(k * x) + B * (np.sinh(k * x) - np.sin(k * x))

# -----------------------------
# Численное интегрирование
# -----------------------------
def integrate(f, a, b, n_points=400):
    x = np.linspace(a, b, n_points)
    y = f(x)
    return np.trapz(y, x)

# -----------------------------
# Матрица жесткости K
# -----------------------------
K = np.zeros((N_basis, N_basis))
for l in range(N_basis):
    for m in range(N_basis):
        integrand = lambda x: EI * N_deriv4_funcs[m](x) * N_num(l, x)
        K[l, m] = integrate(integrand, 0.0, L)

# -----------------------------
# Вектор правой части b
# -----------------------------
b_vec = np.zeros(N_basis)
for l in range(N_basis):
    integrand_b = lambda x: N_num(l, x) * w(x)
    b_vec[l] = integrate(integrand_b, 0.0, L)

# -----------------------------
# Решение СЛАУ
# -----------------------------
u = np.linalg.solve(K, b_vec)

print("\nМатрица K:")
print(K)
print("\nВектор b:")
print(b_vec)
print("\nКоэффициенты u:")
print(u)

# -----------------------------
# Приближенное решение Галеркина
# -----------------------------
x_plot = np.linspace(0.0, L, 400)
solution = np.zeros_like(x_plot)
for m in range(N_basis):
    solution += u[m] * N_num(m, x_plot)

# -----------------------------
# График
# -----------------------------
plt.figure(figsize=(8, 5))
plt.plot(x_plot, solution, label='Решение Галеркина', color='blue')
plt.xlabel('x')
plt.ylabel('u(x)')
plt.title('Прогиб консольной балки (метод Галеркина)')
plt.legend()
plt.grid(True)
plt.show()
