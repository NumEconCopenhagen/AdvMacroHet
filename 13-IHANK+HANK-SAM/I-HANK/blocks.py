import numba as nb

from GEModelTools import lag, prev, next

@nb.njit
def central_bank(par,ini,ss,Y,eps_i,r):

    r[:] = ss.r + par.phi_Y*(Y/ss.Y-1) + eps_i


@nb.njit
def exchange_rate(par,ini,ss,r,rstar,Q):

    # UIP, solved backwards from the steady state: 1+r_t = (1+r*_t)Q_{t+1}/Q_t
    for t_ in range(par.T):
        t = par.T-1-t_
        Q[t] = next(Q,t,ss.Q)*(1+rstar[t])/(1+r[t])


@nb.njit
def prices(par,ini,ss,Q,pH,pHstar):

    # a. price of home goods relative to the CPI, from the CES price index
    pH[:] = ((1-par.alpha*Q**(1-par.eta))/(1-par.alpha))**(1/(1-par.eta))

    # b. price of home goods for foreigners, in foreign goods
    pHstar[:] = pH/Q


@nb.njit
def government(par,ini,ss,G,pH,Y,r,T,B,tau):

    for t in range(par.T):

        B_lag = prev(B,t,ini.B)
        r_lag = prev(r,t,ini.r)

        T[t] = ss.T + par.phi_B*(B_lag-ss.B) + par.phi_G*(G[t]-ss.G)
        B[t] = (1+r_lag)*B_lag + pH[t]*G[t] - T[t]

    # wages and dividends are taxed at the same rate
    tau[:] = T/(pH*Y)


@nb.njit
def mutual_fund(par,ini,ss,pH,Y,tau,r,X,Z,div,pD,ra):

    # a. after-tax real income, split into wages and dividends
    X[:] = (1-tau)*pH*Y
    Z[:] = X/par.mu
    div[:] = (1-1/par.mu)*X

    # b. equity price
    for t_ in range(par.T):
        t = par.T-1-t_
        pD[t] = (next(div,t,ss.div)+next(pD,t,ss.pD))/(1+r[t])

    # c. ex-post return: r_{t-1} for t>0, revaluation of equity at t=0
    ra[:] = (div+pD)/lag(ini.pD,pD)-1


@nb.njit
def market_clearing(par,ini,ss,Y,C_hh,G,pH,pHstar,Q,Cstar,CH,CF,CHstar,NX,clearing_Y):

    # a. demand for home and foreign goods
    CH[:] = (1-par.alpha)*pH**(-par.eta)*C_hh
    CF[:] = par.alpha*Q**(-par.eta)*C_hh
    CHstar[:] = par.alpha*pHstar**(-par.gamma)*Cstar

    # b. net exports
    NX[:] = pH*CHstar - Q*CF

    # c. goods market
    clearing_Y[:] = Y - CH - CHstar - G
