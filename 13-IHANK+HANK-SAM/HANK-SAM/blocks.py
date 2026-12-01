import numba as nb

from GEModelTools import lag, lead

@nb.njit
def labor_market(par,ini,ss,Y,u,lam):

    # a. each employed worker produces one unit
    u[:] = 1-Y

    # b. job-finding rate consistent with the path of unemployment
    u_lag = lag(ini.u,u)
    lam[:] = (u_lag + par.delta*(1-u_lag) - u)/u_lag


@nb.njit
def firms(par,ini,ss,lam,theta,lam_v,J,px):

    # a. matching
    theta[:] = (lam/par.m_bar)**(1/(1-par.xi))
    lam_v[:] = par.m_bar*theta**(-par.xi)

    # b. free entry gives the job value, the job value gives the wholesale price
    J[:] = par.kappa/lam_v
    J_plus = lead(J,ss.J)
    px[:] = par.w + J - par.beta_firm*(1-par.delta)*J_plus


@nb.njit
def government(par,ini,ss,G,B_target,Y,u,tax,B):

    for t in range(par.T):

        B_lag = B[t-1] if t > 0 else ini.B
        spending = (1+par.r)*B_lag + G[t] + par.b_bar*u[t]

        if par.risk:

            # a. HANK-SAM: slow tax rule, close a share omega of the gap to the tax rate that brings debt back to ss
            tax_bar = (spending-ss.B)/Y[t]
            tax[t] = ss.tax + par.omega*(tax_bar-ss.tax)
            B[t] = spending - tax[t]*Y[t]

        else:

            # b. no change in risk: debt follows the HANK-SAM path (shock B_target), the tax rate adjusts every month
            B[t] = B_target[t]
            tax[t] = (spending-B[t])/Y[t]


@nb.njit
def household_inputs(par,ini,ss,Y,tax,lam,lam_hh,transfer):

    if par.risk:

        # a. HANK-SAM: households face the true job-finding rate
        lam_hh[:] = lam
        transfer[:] = 0.0

    else:

        # b. no change in risk: job-finding stays at ss, the income gain from output is shared equally
        lam_hh[:] = ss.lam
        transfer[:] = (1-tax-par.b_bar)*(Y-ss.Y)


@nb.njit
def market_clearing(par,ini,ss,Y,C_hh,G,A_hh,B,clearing_Y,clearing_A):

    clearing_Y[:] = Y-C_hh-G
    clearing_A[:] = A_hh-B
