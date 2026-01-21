"""
Multiple-Shooting Trajectory Optimization Example
Problem: A (2D) person with a jetpack that can only provide an upward thrust
is trying to land on a target at (x_target, 0). Derive the feedforward control
law that brings this person to the target while minimizing fuel usage
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from functools import partial

m = 75.0 # kg
g = 9.81 # m/s^2
x_target = 20. # m
y_target = 0.  # m

def controlled_dynamics(t, x, w):
    # Interpolate control
    T = w[-1]
    N = int((len(w)-1)/5)
    F_points = w[:N]
    t_points = np.linspace(0, T, len(F_points))
    F_func = interp1d(t_points, F_points) # linear interpolation between the points

    if t >= t_points[-1]:
        F = F_func(t_points[-1])
    else:
        F = F_func(t)

    # Dynamics
    xdot = np.zeros_like(x)
    xdot[0] = x[1]
    xdot[2] = x[3]
    xdot[3] = F/m - g

    return xdot

def cost(w):
    # Use trapezoidal rule to integrate square of control effort
    N = int((len(w)-1)/5)
    F = w[:N]
    dt = w[-1] / (N-1)
    val = (0.5*F[0]**2 + np.sum(np.square(F[1:-1])) + 0.5*F[-1]**2)*dt
    return val

def constraints(w):
    # Extract quantities from w
    N = int((len(w)-1)/5)
    F = w[:N]
    x = w[N:-1].reshape((4, N))
    T = w[-1]
    dt = T / (N-1)

    # Inequality constraint
    gineq = -F

    # Equality constraints
    geq_ic = x[:, 0] - np.array([0, 1, 0, 1]) # initial conditions
    geq_fc = x[:,-1] - np.array([x_target, 1, y_target, 0]) # final conditions

    # Solve dynamics
    def_con = np.zeros((4, N-1))
    t = np.linspace(0, T, N)
    for i in range(N-1):
        t0, tf = t[i], t[i+1]
        x0 = x[:, i]
        dynamics = partial(controlled_dynamics, w = w)
        sol = solve_ivp(dynamics, (t0, tf), x0)
        x_out = sol.y # (n, steps)
        def_con[:,i] = x_out[:,-1] - x[:, i+1]
    def_con = def_con.reshape((-1,))

    geq = np.hstack((geq_ic, geq_fc, def_con))

    return gineq, geq