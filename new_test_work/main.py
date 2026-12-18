import numpy as np
import matplotlib.pyplot as plt
import astroid

# вывод аналитических формул
print("r'(t) =", (astroid.dx, astroid.dy))
print("r''(t) =", (astroid.ddx, astroid.ddy))
print("k(t) =", astroid.k)
print("n(t) =", (astroid.nx, astroid.ny))
print("Эволюта: X(t) =", astroid.X, ", Y(t) =", astroid.Y)

# кривая и эволюта
t_vals = np.linspace(0, 2 * np.pi, 1000)
x_vals = astroid.x_func(t_vals)
y_vals = astroid.y_func(t_vals)
X_vals = astroid.X_func(t_vals)
Y_vals = astroid.Y_func(t_vals)

# точка t0 = pi/4 и соприкасающаяся окружность
t0 = np.pi / 4
x0 = astroid.x_func(t0)
y0 = astroid.y_func(t0)
cx = astroid.X_func(t0)
cy = astroid.Y_func(t0)
k0 = astroid.k_func(t0)
R = 1 / k0

phi = np.linspace(0, 2 * np.pi, 400)
circ_x = cx + R * np.cos(phi)
circ_y = cy + R * np.sin(phi)

print(f"\nПри t0 = pi/4: k = {k0:.4f}, R = {R:.4f}")
print(f"Точка: ({x0:.4f}, {y0:.4f}), центр кривизны: ({cx:.4f}, {cy:.4f})")

# графики
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(x_vals, y_vals, label="Астроида")
ax1.plot(X_vals, Y_vals, label="Эволюта")
ax1.plot(circ_x, circ_y, "--", label="Соприкасающаяся окружность")
ax1.plot([x0, cx], [y0, cy], "r-", label=f"Радиус кривизны R = {R:.1f}")
ax1.plot(x0, y0, "ro")
ax1.plot(cx, cy, "ko")
ax1.set_aspect("equal")
ax1.grid(True)
ax1.legend()
ax1.set_title("Астроида, эволюта и окружность")

# график кривизны
t_k = np.linspace(0.01, 2 * np.pi - 0.01, 1000)
k_vals = astroid.k_func(t_k)
k_vals[k_vals > 5] = np.nan
ax2.plot(t_k, k_vals, label="k(t)")
ax2.plot(t0, k0, "ro", label=f"t0 = pi/4, k = {k0:.3f}")
ax2.set_ylim(0, 5)
ax2.grid(True)
ax2.legend()
ax2.set_title("Кривизна k(t)")
ax2.set_xlabel("t")

plt.tight_layout()
plt.show()