import numpy as np
import sympy as sym

x = sym.Symbol('x')

fx = 2*x**2
gx = 4*x**3 - 3*x**4

df = sym.diff(fx, x)
dg = sym.diff(gx, x)

hx = fx*gx
dh = sym.diff(hx, x)

dh_manual = df*gx + fx*dg

# demonstrating the chain-rule in derivatives
ix = (gx)**5
dix = sym.diff(ix, x)
dix_manual = 5 * (gx)**4 * dg

print('dix: ', dix)
print('dix_manual: ', dix_manual)
