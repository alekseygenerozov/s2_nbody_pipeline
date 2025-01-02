import numpy as np
from scipy.special import hyp2f1

def rho_from_menc(m0, r0, gamma):
    return  m0 * (3. - gamma)/ (4. * np.pi * r0**3.)

def menc_calc(params, r):
    return params['menc_rb'] * (r / params['rb'])**(3.0-params['gamma'])

def prec_analytic(params, sma, ecc, Mbh):
    mextended = menc_calc(params, sma)
    nu_r = np.sqrt(Mbh / sma**3.)
    gamma = params['gamma']
    return -nu_r * np.sqrt(1 - ecc**2.) * (3.0-gamma)/2.0 * hyp2f1(gamma/2.0-0.5, gamma/2.0, 2.0, ecc*ecc) * (mextended / Mbh)

def diff_coeffs_time_series(xs, delta_t):
    xbar = np.mean(xs)
    npts = len(xs)
    Dx = (xbar - xs[0]) * 2. / (delta_t * npts)

    ts = np.linspace(0, npts-1, npts) * delta_t
    x_expected = xs[0] + Dx * ts 
    xR = xs - x_expected
    xR = np.diff(xR)

    Dxx = np.mean(xR**2.) / delta_t

    return Dx, Dxx

def get_dev(series, *, end_first_orb=201, frac_norm=None):
    mean_dev = []
    p90_dev = []
    series = np.atleast_2d(series)
    if frac_norm is None:
        frac_norm = [True] * len(series)
    for ii,ss in enumerate(series):
        dev = np.abs(ss[:end_first_orb + 1] - ss[0])
        if frac_norm[ii]:
            dev = np.abs(dev / ss[0])
        mean_dev.append(np.mean(dev))
        p90_dev.append(np.percentile(dev, 90))    

    return mean_dev, p90_dev

def get_sdev(series, *, end_first_orb=201, frac_norm=True):
    s_dev = []
    series = np.atleast_2d(series)
    if frac_norm is None:
        frac_norm = [True] * len(series)
    for ii,ss in enumerate(series):
        dev = (ss[:end_first_orb + 1] - ss[0])
        if frac_norm[ii]:
            dev = (dev / ss[0])
        s_dev.append(np.std(dev))

    return s_dev
    