import sympy as sp

t = sp.Symbol("t", real=True)
a = 3
x = a * sp.cos(t)**3
y = a * sp.sin(t)**3

# скорость r'(t)
dx = sp.diff(x, t)
dy = sp.diff(y, t)

# ускорение r''(t)
ddx = sp.diff(dx, t)
ddy = sp.diff(dy, t)

# кривизна
num = dx * ddy - dy * ddx
den = dx**2 + dy**2
k = sp.simplify(sp.Abs(num) / den**sp.Rational(3, 2))

# единичная нормаль n(t)
speed = sp.sqrt(den)
nx = sp.simplify(dy / speed)
ny = sp.simplify(-dx / speed)

# эволюта (центры кривизны)
X = sp.simplify(x - dy * den / num)
Y = sp.simplify(y + dx * den / num)

x_func = sp.lambdify(t, x, "numpy")
y_func = sp.lambdify(t, y, "numpy")
X_func = sp.lambdify(t, X, "numpy")
Y_func = sp.lambdify(t, Y, "numpy")
k_func = sp.lambdify(t, k, "numpy")