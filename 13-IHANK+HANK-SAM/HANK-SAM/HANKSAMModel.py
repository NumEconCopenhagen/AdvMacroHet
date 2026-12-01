import numpy as np
from EconModel import EconModelClass
from GEModelTools import GEModelClass

import household_problem
import steady_state
import blocks

class HANKSAMModelClass(EconModelClass,GEModelClass):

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
        self.inputs_hh = ['tax','transfer'] # direct inputs
        self.inputs_hh_z = ['lam_hh'] # transition matrix inputs
        self.outputs_hh = ['a','c'] # outputs
        self.intertemps_hh = ['vbeg_a'] # intertemporal variables

        # c. GE
        self.shocks = ['G','B_target'] # exogenous inputs
        self.unknowns = ['Y'] # endogenous inputs
        self.targets = ['clearing_A'] # targets

        # d. all variables
        self.blocks = [
            'blocks.labor_market',
            'blocks.firms',
            'blocks.government',
            'blocks.household_inputs',
            'hh',
            'blocks.market_clearing'
        ]

        # e. functions
        self.solve_hh_backwards = household_problem.solve_hh_backwards

    def setup(self):
        """ set baseline parameters (monthly) """

        par = self.par

        # a. model type: True for HANK-SAM, False for the same model without the change in risk
        par.risk = True

        # b. households
        par.Nfix = 1
        par.Nz = 2 # employed, unemployed
        par.sigma = 2.0 # inverse of intertemporal elasticity of substitution
        par.beta = np.nan # discount factor (determined in ss)
        par.wealth_target = 0.05 # household wealth relative to annual income
        par.r = 1.02**(1/12)-1 # real interest rate, fixed by the central bank

        # c. labor market and firms
        par.delta = 0.02 # separation rate
        par.lambda_ss = 0.30 # job-finding rate
        par.filling_ss = 0.70 # vacancy-filling rate
        par.xi = 0.6 # matching elasticity
        par.m_bar = np.nan # matching efficiency (determined in ss)
        par.w = 0.90 # real wage
        par.px_ss = 0.95 # wholesale price
        par.beta_firm = 0.975**(1/12) # discount factor of firms
        par.kappa = np.nan # vacancy cost (determined in ss)

        # d. government
        par.tax_ss = 0.30 # tax rate on output
        par.replacement = 0.60 # UI relative to after-tax income of the employed
        par.b_bar = np.nan # UI benefit (determined in ss)
        par.omega = 0.05 # share of the budget gap closed by taxes each month

        # e. grids
        par.a_min = 0.0 # minimum point in grid for a
        par.a_max = 60.0 # maximum point in grid for a
        par.Na = 200 # number of grid points

        # f. misc.
        par.T = 400 # length of path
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
