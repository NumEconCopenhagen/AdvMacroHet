# find steady state

import time
import numpy as np
from scipy import optimize

from consav import elapsed
from consav.grids import equilogspace

def prepare_hh_ss(model):
    """ prepare the household block for finding the steady state """

    par = model.par
    ss = model.ss

    # a. grids and transition matrix
    par.a_grid[:] = equilogspace(par.a_min,par.a_max,par.Na)
    ss.z_trans[0] = np.array([[1-par.delta,par.delta],[ss.lam_hh,1-ss.lam_hh]])

    # b. initial distribution: everybody at zero assets
    ss.Dbeg[0,:,0] = np.array([1-ss.u,ss.u])
    ss.Dbeg[0,:,1:] = 0.0

    # c. initial guess for intertemporal variables
    income = np.array([1-ss.tax,par.b_bar])
    v_a = ((1+par.r)*par.a_grid[np.newaxis,:] + income[:,np.newaxis])**(-par.sigma)
    ss.vbeg_a[0] = ss.z_trans[0]@v_a

def evaluate_ss(model):
    """ evaluate steady state given beta """

    par = model.par
    ss = model.ss

    # a. labor market
    ss.lam = ss.lam_hh = par.lambda_ss
    ss.u = par.delta/(par.delta+par.lambda_ss)
    ss.Y = 1-ss.u

    # b. firms
    ss.lam_v = par.filling_ss
    ss.theta = par.lambda_ss/par.filling_ss
    par.m_bar = par.lambda_ss/ss.theta**(1-par.xi)
    ss.px = par.px_ss
    ss.J = (par.px_ss-par.w)/(1-par.beta_firm*(1-par.delta))
    par.kappa = par.filling_ss*ss.J

    # c. households
    ss.tax = par.tax_ss
    par.b_bar = par.replacement*(1-par.tax_ss)
    ss.transfer = 0.0
    model.solve_hh_ss()
    model.simulate_hh_ss()

    # d. government: debt equals household wealth, spending from the budget
    ss.B = ss.B_target = ss.A_hh
    ss.G = ss.tax*ss.Y - par.b_bar*ss.u - par.r*ss.B

    # e. market clearing
    ss.clearing_Y = ss.Y-ss.C_hh-ss.G
    ss.clearing_A = ss.A_hh-ss.B

def obj_ss(beta,model):
    """ wealth relative to annual income minus its target """

    par = model.par
    ss = model.ss

    par.beta = beta
    evaluate_ss(model)
    income_annual = 12*((1-ss.u)*(1-ss.tax) + ss.u*par.b_bar)

    return ss.A_hh/income_annual - par.wealth_target

def find_ss(model,do_print=False):
    """ find the steady state """

    par = model.par
    ss = model.ss

    t0 = time.time()

    beta = optimize.brentq(obj_ss,0.85**(1/12),0.95**(1/12),args=(model,),xtol=1e-12)
    obj_ss(beta,model)

    if do_print:

        print(f'steady state found in {elapsed(t0)}')
        print(f' beta = {par.beta**12:8.4f} (annual)')
        print(f' G/Y  = {ss.G/ss.Y:8.4f}')
        print(f' J    = {ss.J:8.4f}, kappa = {par.kappa:8.4f}')
        print(f'Discrepancy in Y = {ss.clearing_Y:12.8f}')
