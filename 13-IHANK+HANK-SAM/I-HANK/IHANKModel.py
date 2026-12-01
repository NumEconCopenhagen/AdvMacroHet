import numpy as np
from EconModel import EconModelClass
from GEModelTools import GEModelClass

import household_problem
import steady_state
import blocks

class IHANKModelClass(EconModelClass,GEModelClass):

    #########
    # setup #
    #########

    def settings(self):
        """ fundamental settings """

        # a. namespaces
        self.namespaces = ['par','ss','ini','path','sim']

        # b. household
        self.grids_hh = ['a'] # grids
        self.pols_hh = ['a'] # policy functions
        self.inputs_hh = ['Z','ra'] # direct inputs
        self.inputs_hh_z = [] # transition matrix inputs
        self.outputs_hh = ['a','c'] # outputs
        self.intertemps_hh = ['vbeg_a'] # intertemporal variables

        # c. GE
        self.shocks = ['eps_i','rstar','G','Cstar'] # exogenous inputs
        self.unknowns = ['Y'] # endogenous inputs
        self.targets = ['clearing_Y'] # targets

        # d. all variables
        self.blocks = [
            'blocks.central_bank',
            'blocks.exchange_rate',
            'blocks.prices',
            'blocks.government',
            'blocks.mutual_fund',
            'hh',
            'blocks.market_clearing'
        ]

        # e. functions
        self.solve_hh_backwards = household_problem.solve_hh_backwards

    def setup(self):
        """ set baseline parameters (quarterly) """

        par = self.par

        # a. households
        par.Nfix = 1
        par.sigma = 2.0 # inverse of intertemporal elasticity of substitution
        par.beta = np.nan # discount factor (determined in ss)
        par.wealth_target = 1.0 # household wealth relative to quarterly output

        # b. income process
        par.rho_z = 0.95 # AR(1) parameter
        par.sigma_psi = 0.10 # std. of psi
        par.Nz = 7 # number of productivity states

        # c. open economy
        par.alpha = 0.4 # import share (openness)
        par.eta = 0.5 # elasticity between home and foreign goods (must differ from 1)
        par.gamma = 0.5 # price elasticity of exports

        # d. firms
        par.mu = np.nan # markup (determined in ss)

        # e. government and central bank
        par.phi_B = 0.1 # tax response to debt
        par.phi_G = 0.0 # share of spending paid by taxes in the same quarter
        par.phi_Y = 0.0 # real rate response to output
        par.r_ss = 0.005 # real interest rate

        # f. grids
        par.a_min = 0.0 # minimum point in grid for a
        par.a_max = 100.0 # maximum point in grid for a
        par.Na = 200 # number of grid points

        # g. misc.
        par.T = 300 # length of path
        par.max_iter_solve = 50_000 # maximum number of iterations when solving
        par.max_iter_simulate = 50_000 # maximum number of iterations when simulating
        par.max_iter_broyden = 100 # maximum number of iteration when solving eq. system
        par.tol_solve = 1e-12 # tolerance when solving
        par.tol_simulate = 1e-12 # tolerance when simulating
        par.tol_broyden = 1e-10 # tolerance when solving eq. system

    def allocate(self):
        """ allocate model """

        self.allocate_GE()

    prepare_hh_ss = steady_state.prepare_hh_ss
    find_ss = steady_state.find_ss
