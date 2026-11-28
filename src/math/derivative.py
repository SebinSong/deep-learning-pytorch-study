import numpy as np
import matplotlib.pyplot as plt
import sympy as sym

symplot = sym.plot

x = sym.symbols('x')
fx = 2 * x**2
df = sym.diff(fx, x)

# symplot(fx, (x, -4, 4), title='The function')
# plt.show()

# Create a symbolic function for ReLU
def _():
  relu = sym.Max(0, x)
  sigmoid = 1 / (1 + sym.exp(-x))

  p = symplot(relu, (x, -4 , 4), label='ReLU', show=False, line_color='blue')
  p.extend( symplot(sigmoid, (x, -4, 4), label='Sigmoid', show=False, line_color='red') )
  p.legend = True
  p.title = 'Various DL functions'
  p.show()

_()
