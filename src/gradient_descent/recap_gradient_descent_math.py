import numpy as np
import sympy as sym
import matplotlib.pyplot as plt

symplot = sym.plot

# Some sympy practice
def _():
  x, t, z, nu = sym.symbols('x t z nu')
  sym.init_printing(use_unicode=True)

  f1 = sym.sin(x) * sym.exp(x)
  df1 = sym.diff(f1, x)
  idf1 = sym.integrate(df1)

  f2 = sym.sin(x) / x
  limf2 = sym.limit(f2, x, 0)

  f3 = x**2 - 2
  solved_f3 = sym.solve(f3, x)
  print(solved_f3)

# Finding a minimum of a function
def _():
  x = sym.Symbol('x')
  f1 = 3*x**2 - 3*x + 4
  df1 = sym.diff(f1, x)
  solved =sym.solve(df1, x)
  print('solved: ', solved, type(solved[0]), len(solved))

def fx(x):
  return 3*x**2 - 3*x + 4

def dfx(x):
  return 6*x - 3

x_range = np.linspace(-2, 2, 2001)
fxs = fx(x_range)
dfxs = dfx(x_range)
min_i = np.argmin(fxs)
min_x = x_range[min_i]
min_dx = dfxs[min_i]
print(f'{min_i=}, {min_x=}, {min_dx=}')

plt.plot(x_range, fxs, x_range, dfx(x_range))
plt.xlim(x_range[[0, -1]])
plt.grid()
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend(['y', 'dy'])
plt.show()
