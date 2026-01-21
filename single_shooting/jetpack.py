"""
Single-Shooting Trajectory Optimization Example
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
    F_points = w[:-1]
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
    F = w[:-1]
    dt = w[-1] / (len(F)-1)
    val = (0.5*F[0]**2 + np.sum(np.square(F[1:-1])) + 0.5*F[-1]**2)*dt
    #val = np.sum(np.square(F[:-1]))*dt
    return val

def constraints(w):
    # Solve dynamics
    T = w[-1]
    z0 = np.array([0., 1., 0., 1.]) # Define z = [x, xdot, y, ydot]
    dynamics = partial(controlled_dynamics, w = w)
    sol = solve_ivp(dynamics, (0, T), z0)
    z_out = sol.y # (n, steps)

    # Get final position
    x_final = z_out[0, -1]
    y_final = z_out[2, -1]
    ydot_final = z_out[3, -1]

    # Fill out constraint vector: c = [x_final, y_final, ydot_final]
    c = np.empty(len(w)+2)
    c[:-3] = w[:-1]
    c[-3:] = np.array([x_final-x_target, y_final-y_target, ydot_final])

    return c