# solving the household problem

import numpy as np
import numba as nb

from consav.linear_interp import interp_1d_vec

@nb.njit
def solve_hh_backwards(par,z_trans,tax,transfer,lam_hh,vbeg_a_plus,vbeg_a,a,c):
    """ solve backwards with vbeg_a from previous iteration (here vbeg_a_plus) """

    # a. transition matrix from t-1 to t, rows are employed and unemployed in t-1
    z_trans[0,0,0] = 1-par.delta
    z_trans[0,0,1] = par.delta
    z_trans[0,1,0] = lam_hh
    z_trans[0,1,1] = 1-lam_hh

    # b. income: after-tax output when employed, untaxed UI when unemployed
    income = np.array([1-tax,par.b_bar]) + transfer

    # c. solve step
    for i_z in range(par.Nz):

        # i. EGM
        c_endo = (par.beta*vbeg_a_plus[0,i_z])**(-1/par.sigma)
        m_endo = c_endo + par.a_grid

        # ii. interpolation to fixed grid
        m = (1+par.r)*par.a_grid + income[i_z]
        interp_1d_vec(m_endo,par.a_grid,m,a[0,i_z])
        a[0,i_z,:] = np.fmax(a[0,i_z,:],0.0)
        c[0,i_z] = m-a[0,i_z]

    # d. expectation step
    v_a = (1+par.r)*c[0]**(-par.sigma)
    vbeg_a[0] = z_trans[0]@v_a
