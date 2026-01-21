"""
Hermite Simpson Collocation Trajectory Optimization Example
Problem: A (2D) person with a jetpack that can only provide an upward thrust
is trying to land on a target at (x_target, 0). Derive the feedforward control
law that brings this person to the target while minimizing fuel usage
"""

import numpy as np

m = 75.0 # kg
g = 9.81 # m/s^2
x_target = 20. # m
y_target = 0.  # m

def cost(w):
    # Use Simpson Quadrature to integrate square of control effort
    N = int((len(w)-1)/5)
    F = w[:N]
    u2 = np.square(F)
    dt = w[-1] / (N-1)
    val = dt*2*np.sum(u2[:-1] + u2[1:] + F[:-1]*F[1:])/6
    #val = (0.5*F[0]**2 + np.sum(np.square(F[1:-1])) + 0.5*F[-1]**2)*dt
    return val

def constraints(w):
    # Extract quantities from w
    N = int((len(w)-1)/5)
    F = w[:N]
    x = w[N:-1].reshape((4, N))
    T = w[-1]
    dt = T / (N-1)

    xdot = np.zeros_like(x)
    xdot[0,:] = x[1,:]
    xdot[2,:] = x[3,:]
    xdot[3,:] = F/m - g

    # Inequality constraint
    gineq = -F

    # Equality constraints
    geq_ic = x[:, 0] - np.array([0, 1, 0, 1]) # initial conditions
    geq_fc = x[:,-1] - np.array([x_target, 1, y_target, 0]) # final conditions
    
    # Defect constraints
    # Find dynamics at half point
    F_half = (F[:-1] + F[1:])/2
    x_half = (x[:,:-1] + x[:,1:])/2 + dt*(xdot[:,:-1] - xdot[:,1:])/8
    xdot_half = np.zeros_like(x_half)
    xdot_half[0,:] = x_half[1,:]
    xdot_half[2,:] = x_half[3,:]
    xdot_half[3,:] = F_half/m - g

    def_con = x[:,1:] - x[:,:-1] - dt*(xdot[:,:-1] + xdot[:,1:] + 4*xdot_half)/6
    def_con = def_con.reshape((-1,))

    geq = np.hstack((geq_ic, geq_fc, def_con))

    return gineq, geq