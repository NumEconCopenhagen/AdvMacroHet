# find steady state

import time
import numpy as np
from scipy import optimize

from consav import elapsed
from consav.grids import equilogspace
from consav.markov import log_rouwenhorst

def prepare_hh_ss(model):
    """ prepare the household block for finding the steady state """

    par = model.par
    ss = model.ss

    # a. grids and transition matrix
    par.a_grid[:] = equilogspace(par.a_min,par.a_max,par.Na)
    par.z_grid[:],ss.z_trans[0],z_ergodic,_,_ = log_rouwenhorst(par.rho_z,par.sigma_psi,n=par.Nz)

    # b. initial distribution: everybody at zero assets
    ss.Dbeg[0,:,0] = z_ergodic
    ss.Dbeg[0,:,1:] = 0.0

    # c. initial guess for intertemporal variables
    v_a = ((1+ss.ra)*par.a_grid[np.newaxis,:] + ss.Z*par.z_grid[:,np.newaxis])**(-par.sigma)
    ss.vbeg_a[0] = ss.z_trans[0]@v_a

def obj_ss(beta,model):
    """ household wealth minus the value of equity, given beta """

    model.par.beta = beta
    model.solve_hh_ss()
    model.simulate_hh_ss()

    return model.ss.A_hh - model.ss.pD

def find_ss(model,do_print=False):
    """ find the steady state """

    par = model.par
    ss = model.ss

    t0 = time.time()

    # a. shocks and prices
    ss.eps_i = 0.0
    ss.r = ss.rstar = ss.ra = par.r_ss
    ss.Y = ss.Q = ss.pH = ss.pHstar = ss.Cstar = 1.0

    # b. government is idle
    ss.G = ss.T = ss.B = ss.tau = 0.0

    # c. income and equity: households hold only equity, so the markup sets wealth
    par.mu = 1/(1-par.r_ss*par.wealth_target)
    ss.X = 1.0
    ss.Z = ss.X/par.mu
    ss.div = (1-1/par.mu)*ss.X
    ss.pD = ss.div/ss.r

    # d. households: beta such that they want to hold the equity
    par.beta = optimize.brentq(obj_ss,0.95,1/(1+par.r_ss)-1e-4,args=(model,),xtol=1e-12)
    obj_ss(par.beta,model)

    # e. market clearing: balanced trade
    ss.CH = (1-par.alpha)*ss.C_hh
    ss.CF = par.alpha*ss.C_hh
    ss.CHstar = par.alpha*ss.Cstar
    ss.NX = ss.pH*ss.CHstar - ss.Q*ss.CF
    ss.clearing_Y = ss.Y - ss.CH - ss.CHstar - ss.G

    if do_print:

        print(f'steady state found in {elapsed(t0)}')
        print(f' beta = {par.beta:8.4f}, mu = {par.mu:8.4f}')
        print(f' A_hh = {ss.A_hh:8.4f}, C_hh = {ss.C_hh:8.4f}')
        print(f'Discrepancy in Y = {ss.clearing_Y:12.8f}')
