"""
Direction Collocation Trajectory Optimization Example
Problem: Move a (2D) block on a flat surface to the target position in minimum time
while staying below force limits
"""

import numpy as np

m = 1.0
Fmax = 10.
Fmin = -Fmax

# m, m/s
s0, sdot0 = 0., 0.
sf, sdotf = 5., 0.

def cost(w):
    # Use trapezoidal integration if integral is required
    return w[-1]

def constraints(w):
    # Extract quantities from w
    N = int((len(w)-1)/3)
    F = w[:N]
    # s = w[N:2*N]
    # ds = w[2*N:3*N]
    x = w[N:-1].reshape((2, N))
    T = w[-1]
    dt = T / (N-1)

    xdot = np.zeros_like(x)
    xdot[0,:] = x[1,:]
    xdot[1,:] = F/m

    # Inequality constraints
    g = np.hstack((-T, F-Fmax, Fmin-F))

    # Equality constrains
    geq_ic = np.array([x[0,0] - s0, x[1,0] - sdot0])   # initial conditions
    geq_fc = np.array([x[0,-1] - sf, x[1,-1] - sdotf]) # final conditions

    # Defect constraints
    # Use Forward Euler integration
    # s_con = (s[1:] - s[:-1])/dt - ds[:-1]
    # ds_con = (ds[1:] - ds[:-1])/dt - F[:-1]/m

    # Use trapezoidal integration
    # s_con = (s[1:] - s[:-1] - dt/2*(ds[1:]+ds[:-1]))
    # ds_con = (ds[1:] - ds[:-1] - dt/2*(F[1:]+F[:-1])/m)
    def_con = x[:,1:] - x[:,:-1] - dt*(xdot[:,1:] + xdot[:,:-1])/2
    def_con = def_con.reshape((-1,))
    
    geq = np.hstack((geq_ic, geq_fc, def_con))

    return g, geq