import numpy as np
import matplotlib.pyplot as plt
from math import pi
import sympy as sp

# Параметры
EI = 1
L = 10
N_basis = 3

# Распределенная нагрузка w(x)
def w(x):
    # пример: линейная нагрузка
    return 1.0 + 0.5*x
# Символьная переменная
x_sym = sp.symbols('x')
m_sym = sp.symbols('m', integer=True)

# Символьная базисная функция
def N_sym(m):
    k = (pi/2 + pi*m)/L
    B = - (sp.cosh(k*L) + sp.cos(k*L)) / (sp.sinh(k*L) + sp.sin(k*L))
    return sp.cosh(k*x_sym) - sp.cos(k*x_sym) + B*(sp.sinh(k*x_sym) - sp.sin(k*x_sym))

# Преобразуем 4-ю производную к функции для численных вычислений
N_deriv4_funcs = []
for m in range(N_basis):
    
    N_m = N_sym(m)
    d4N_m = sp.diff(N_m, x_sym, 4)
    # превращаем в числовую функцию
    d4N_m_func = sp.lambdify(x_sym, d4N_m, modules=['numpy'])
    N_deriv4_funcs.append(d4N_m_func)

# Обычные числовые функции базиса
def N_num(m, x):
    k = (pi / 2 + pi*m) / L
    B = - (np.cosh(k*L) + np.cos(k*L)) / (np.sinh(k*L) + np.sin(k*L))
    return np.cosh(k*x) - np.cos(k*x) + B*(np.sinh(k*x) - np.sin(k*x))

# Интегрирование через трапеций
def integrate(f, a, b, n_points=300):
    x = np.linspace(a, b, n_points)
    y = f(x)
    return np.trapz(y, x)

# Формируем матрицу K
K = np.zeros((N_basis, N_basis))
for l in range(N_basis):
    for m in range(N_basis):
        integrand = lambda x: N_deriv4_funcs[m](x) * N_num(l, x)
        K[l, m] = EI * integrate(integrand, 0, L)

# Вектор правой части b с учетом нагрузки w(x)
b_vec = np.zeros(N_basis)
for l in range(N_basis):
    integrand_b = lambda x: N_num(l, x) * w(x)
    b_vec[l] = integrate(integrand_b, 0, L)

# Решаем СЛАУ
u = np.linalg.solve(K, b_vec)

print("Матрица K:")
print(K)
print("Вектор b:")
print(b_vec)
print("Коэффициенты u:")
print(u)

# Приближенное решение Галеркина
x_plot = np.linspace(0, L, 300)
solution = np.zeros_like(x_plot)
for m in range(N_basis):
    solution += u[m]/2 * N_num(m, x_plot)
print(solution)

# Аналитическое решение для равномерной нагрузки w0
w0 = w(0)
# u_analytical = (w0/(24*EI)) * x_plot**2 * (x_plot**2 - 4*L*x_plot + 6*L**2)
# u_analytical = (w0/(24*EI))*x_plot**4 - (w0*L/(6*EI))*x_plot**3 + (w0*L**2/(2*EI))*x_plot**2

# Построение графиков
plt.figure(figsize=(8,5))
plt.plot(x_plot, solution, label='Решение Галеркина', color='blue')
# plt.plot(x_plot, u_analytical, '--', label='Аналитическое решение (w=const)', color='red')
plt.xlabel('x')
plt.ylabel('u(x) - прогиб')
plt.title('Прогиб балки: Галеркин vs Аналитика')
plt.legend()
plt.grid(True)
plt.show()
