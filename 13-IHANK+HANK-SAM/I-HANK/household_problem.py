# solving the household problem

import numpy as np
import numba as nb

from consav.linear_interp import interp_1d_vec

@nb.njit
def solve_hh_backwards(par,z_trans,Z,ra,vbeg_a_plus,vbeg_a,a,c):
    """ solve backwards with vbeg_a from previous iteration (here vbeg_a_plus) """

    # a. solve step
    for i_z in range(par.Nz):

        # i. EGM
        c_endo = (par.beta*vbeg_a_plus[0,i_z])**(-1/par.sigma)
        m_endo = c_endo + par.a_grid

        # ii. interpolation to fixed grid
        m = (1+ra)*par.a_grid + Z*par.z_grid[i_z]
        interp_1d_vec(m_endo,par.a_grid,m,a[0,i_z])
        a[0,i_z,:] = np.fmax(a[0,i_z,:],par.a_min)
        c[0,i_z] = m-a[0,i_z]

    # b. expectation step
    v_a = (1+ra)*c[0]**(-par.sigma)
    vbeg_a[0] = z_trans[0]@v_a
