import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.integrate import solve_ivp

m1 = 1.0
m2 = 1.0
L1 = 1.0
L2 = 1.0
g = 9.81
t_span = (0, 20)
N = 1000
t_eval = np.linspace(t_span[0], t_span[1], N)
rtol = 1e-8
atol = 1e-8

y0_A = [np.pi/2, 0, np.pi/2 + 0.01, 0]
delta = 1e-6
y0_B = [np.pi/2, 0, np.pi/2 + 0.01 + delta, 0]

def derivatives(t, y):
    theta1, omega1, theta2, omega2 = y
    delta_theta = theta1 - theta2
    cos_d = np.cos(delta_theta)
    sin_d = np.sin(delta_theta)
    cos_2d = np.cos(2 * delta_theta)
    
    denom1 = L1 * (2 * m1 + m2 - m2 * cos_2d)
    num1 = (-g * (2 * m1 + m2) * np.sin(theta1) 
            - m2 * g * np.sin(theta1 - 2 * theta2) 
            - 2 * sin_d * m2 * (omega2**2 * L2 + omega1**2 * L1 * cos_d))
    d_omega1 = num1 / denom1

    denom2 = L2 * (2 * m1 + m2 - m2 * cos_2d)
    num2 = (2 * sin_d * (omega1**2 * L1 * (m1 + m2) 
            + g * (m1 + m2) * np.cos(theta1) 
            + omega2**2 * L2 * m2 * cos_d))
    d_omega2 = num2 / denom2

    return [omega1, d_omega1, omega2, d_omega2]

def solve(y0, r=1e-8, a=1e-8):
    sol = solve_ivp(derivatives, t_span, y0, t_eval=t_eval, method='RK45', rtol=r, atol=a)
    theta1 = sol.y[0]
    theta2 = sol.y[2]
    x1 = L1 * np.sin(theta1)
    y1 = -L1 * np.cos(theta1)
    x2 = x1 + L2 * np.sin(theta2)
    y2 = y1 - L2 * np.cos(theta2)
    return x1, y1, x2, y2, sol.y

def energy(y):
    theta1, omega1, theta2, omega2 = y
    T = (0.5 * (m1 + m2) * L1**2 * omega1**2 
         + 0.5 * m2 * L2**2 * omega2**2 
         + m2 * L1 * L2 * omega1 * omega2 * np.cos(theta1 - theta2))
    V = -(m1 + m2) * g * L1 * np.cos(theta1) - m2 * g * L2 * np.cos(theta2)
    return T + V

def main():
    x1_A, y1_A, x2_A, y2_A, y_A = solve(y0_A)
    x1_B, y1_B, x2_B, y2_B, _ = solve(y0_B)

    fig_traj, ax_traj = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
    ax_traj[0].plot(x2_A, y2_A, color='blue')
    ax_traj[0].set_title(f"A: θ2(0) = {y0_A[2]:.6f}")
    ax_traj[0].set_aspect('equal')
    ax_traj[0].grid(True)

    ax_traj[1].plot(x2_B, y2_B, color='red')
    ax_traj[1].set_title(f"B: θ2(0) = {y0_B[2]:.6f}")
    ax_traj[1].set_aspect('equal')
    ax_traj[1].grid(True)
    plt.show()

    E_A = np.array([energy(y_A[:, i]) for i in range(N)])
    E0 = E_A[0]
    rel_error = np.abs(E_A - E0) / np.abs(E0)

    _, _, _, _, y_A_loose = solve(y0_A, r=1e-5, a=1e-5)
    E_A_loose = np.array([energy(y_A_loose[:, i]) for i in range(N)])
    rel_error_loose = np.abs(E_A_loose - E0) / np.abs(E0)

    plt.figure(figsize=(10, 6))
    plt.plot(t_eval, rel_error, label='rtol=atol=1e-8', color='blue')
    plt.plot(t_eval, rel_error_loose, label='rtol=atol=1e-5', color='red', linestyle='--')
    plt.yscale('log')
    plt.xlabel('t, c')
    plt.ylabel('|E(t) - E(0)| / |E(0)|')
    plt.title('Относительное изменение энергии')
    plt.legend()
    plt.grid(True)
    plt.show()

    fig_anim, ax_anim = plt.subplots(figsize=(6, 6))
    ax_anim.set_xlim(-2.5, 2.5)
    ax_anim.set_ylim(-2.5, 2.5)
    ax_anim.set_aspect('equal')
    ax_anim.grid(True)
    
    line1, = ax_anim.plot([], [], 'o-', lw=2, color='black')
    line2, = ax_anim.plot([], [], 'o-', lw=2, color='black')
    trace, = ax_anim.plot([], [], '-', lw=1, color='blue', alpha=0.5)

    def init():
        line1.set_data([], [])
        line2.set_data([], [])
        trace.set_data([], [])
        return line1, line2, trace

    def animate(i):
        line1.set_data([0, x1_A[i]], [0, y1_A[i]])
        line2.set_data([x1_A[i], x2_A[i]], [y1_A[i], y2_A[i]])
        trace.set_data(x2_A[:i], y2_A[:i])
        return line1, line2, trace

    ani = FuncAnimation(fig_anim, animate, frames=N, init_func=init, blit=True, interval=20)
    plt.show()

if __name__ == "__main__":
    main()