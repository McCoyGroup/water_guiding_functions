import pyvibdmc as pv
import numpy as np
from scipy import interpolate

"""
`ex_args` (dict) keys:
  - 'free_oh' (list[list[int]]): pairs [O, H] for free OHs
  - 'hb_oho' (list[list[int]]): triples [O_d, H_b, O_a] for h-bonded OHs
  - 'bend_hoh' (list[list[int]]): triples [H_1, O, H_2] for HOH bends
  - 'free_dvr' (str): path to .npy DVR file for the free OH wfn
  - 'hb_dvr' (str, optional): path to .npz DVR file  containing 'oo', 'avg' (rbar_hb), 'std' (sigma_hb) for h-bonded OH wfn
  - 'deuterated' (bool, optional): if True, uses D mass and DOD bend frequency (default False)
"""

r_eq = pv.Constants.convert(0.95783997, 'angstroms', to_AU=True)
theta_eq = np.deg2rad(104.5080029)
theta_freq_h = pv.Constants.convert(1668.4590610594878, 'wavenumbers', to_AU=True)
theta_freq_d = pv.Constants.convert(1207.0, 'wavenumbers', to_AU=True)
inv_mh = 1 / pv.Constants.mass('H')
inv_md = 1 / pv.Constants.mass('D')
inv_mo = 1 / pv.Constants.mass('O')

_SPLINE_CACHE = {}


def _get_splines(ex_args):
    free_dvr = ex_args.get('free_dvr')
    hb_dvr = ex_args.get('hb_dvr')
    key = (free_dvr, hb_dvr)
    if key not in _SPLINE_CACHE:
        psi_ref_spl = rbar_ref = sigma_ref = None
        if free_dvr is not None:
            wvfn = np.load(free_dvr)
            psi_ref_spl = interpolate.CubicSpline(wvfn[0], wvfn[1])
            rbar_ref = float(np.average(wvfn[0], weights=wvfn[1]))
            sigma_ref = float(np.sqrt(np.average(wvfn[0]**2, weights=wvfn[1]) - rbar_ref**2))

        rbar_hb_spl = sigma_hb_spl = None
        if hb_dvr is not None:
            hb_data = np.load(hb_dvr)
            rbar_hb_spl = interpolate.CubicSpline(hb_data['oo'], hb_data['avg'])
            sigma_hb_spl = interpolate.CubicSpline(hb_data['oo'], hb_data['std'])

        _SPLINE_CACHE[key] = (psi_ref_spl, rbar_ref, sigma_ref, rbar_hb_spl, sigma_hb_spl)
    return _SPLINE_CACHE[key]


def dot_pdt(v1, v2):
    new_v1 = np.expand_dims(v1, axis=1)
    new_v2 = np.expand_dims(v2, axis=2)
    return np.matmul(new_v1, new_v2).squeeze()


def bond_angle(cds, ang_idx):
    vec1 = cds[:,ang_idx[0]] - cds[:,ang_idx[1]]
    vec2 = cds[:,ang_idx[2]] - cds[:,ang_idx[1]]
    cos_th = dot_pdt(vec1, vec2) / (np.linalg.norm(vec1, axis=1) * np.linalg.norm(vec2, axis=1))
    return np.arccos(np.clip(cos_th, -1.0, 1.0))


def oh_dists(cds, idxs):
    return np.linalg.norm(cds[:,idxs[0]] - cds[:,idxs[1]], axis=1)


def gmat(deuterated=False):
    inv_m = inv_md if deuterated else inv_mh
    return 2.0 * (inv_m + inv_mo * (1.0 - np.cos(theta_eq))) / (r_eq**2)


def angles(hoh, deuterated=False):
    theta_freq = theta_freq_d if deuterated else theta_freq_h
    alpha = theta_freq / gmat(deuterated)
    return (alpha / np.pi)**0.25 * np.exp(-alpha * (hoh - theta_eq)**2 / 2.0)


def deriv_angles(hoh, deuterated=False):
    theta_freq = theta_freq_d if deuterated else theta_freq_h
    alpha = theta_freq / gmat(deuterated)
    x = hoh - theta_eq
    return (alpha / np.pi)**0.25 * (-alpha * x) * np.exp(-alpha * x**2 / 2.0)


def sderiv_angles(hoh, deuterated=False):
    theta_freq = theta_freq_d if deuterated else theta_freq_h
    alpha = theta_freq / gmat(deuterated)
    x = hoh - theta_eq
    return (alpha / np.pi)**0.25 * (alpha**2 * x**2 - alpha) * np.exp(-alpha * x**2 / 2.0)


def hb_xi(r, rbar_hb, sig_hb, rbar_ref, sig_ref):
    return (sig_ref / (sig_hb + 1e-14)) * (r - rbar_hb) + rbar_ref


def hb_xi_derivs(r, rbar_hb, drbar_dR, d2rbar_dR2, sig_hb, dsig_dR, d2sig_dR2, sig_ref):
    abs_sig = np.abs(sig_hb)
    r_minus_rbar = r - rbar_hb
    dxi_dr = sig_ref / (abs_sig + 1e-14)
    sig_inv2 = sig_ref / (sig_hb**2 + 1e-14)

    dxi_dR = -sig_inv2 * dsig_dR * r_minus_rbar - dxi_dr * drbar_dR
    d2xi_drdR = -sig_inv2 * dsig_dR
    d2xi_dR2 = (
        2.0 * (sig_ref / (abs_sig**3 + 1e-14)) * (dsig_dR**2) * r_minus_rbar
        - sig_inv2 * d2sig_dR2 * r_minus_rbar
        + 2.0 * sig_inv2 * dsig_dR * drbar_dR
        - dxi_dr * d2rbar_dR2
    )
    return dxi_dr, dxi_dR, d2xi_drdR, d2xi_dR2


def hb_norm(sig_hb, sig_ref, dsig_dR=None, d2sig_dR2=None):
    abs_sig = np.abs(sig_hb)
    N_hb = np.sqrt(sig_ref / (abs_sig + 1e-14))
    if dsig_dR is None:
        return N_hb
    inv_sig32 = np.sqrt(sig_ref / (abs_sig**3 + 1e-14))
    dN_dR = -0.5 * inv_sig32 * dsig_dR
    d2N_dR2 = 0.75 * np.sqrt(sig_ref / (abs_sig**5 + 1e-14)) * (dsig_dR**2) - 0.5 * inv_sig32 * d2sig_dR2
    return N_hb, dN_dR, d2N_dR2


def trial_wavefunction(cds, ex_args, ret_pdt=True):
    free_oh = ex_args.get('free_oh', [])
    hb_oho = ex_args.get('hb_oho', [])
    bend_hoh = ex_args.get('bend_hoh', [])
    deuterated = ex_args.get('deuterated', False)
    psi_ref_spl, rbar_ref, sig_ref, rbar_hb_spl, sig_hb_spl = _get_splines(ex_args)

    cds = np.asarray(cds)
    n_free, n_bnd, n_bend = len(free_oh), len(hb_oho), len(bend_hoh)
    psi = np.zeros((n_free + n_bnd + n_bend,len(cds)))

    for i, oh in enumerate(free_oh):
        r = oh_dists(cds, oh)
        psi[i] = psi_ref_spl(r)

    for i, (o_d, h_b, o_a) in enumerate(hb_oho):
        r = oh_dists(cds, [o_d, h_b])
        R = oh_dists(cds, [o_d, o_a])
        rbar_hb = rbar_hb_spl(R)
        sig_hb = sig_hb_spl(R)
        xi = hb_xi(r, rbar_hb, sig_hb, rbar_ref, sig_ref)
        psi[n_free + i] = hb_norm(sig_hb, sig_ref) * psi_ref_spl(xi)

    for i, hoh in enumerate(bend_hoh):
        ang = bond_angle(cds, hoh)
        psi[n_free + n_bnd + i] = angles(ang, deuterated=deuterated)

    if ret_pdt:
        return np.prod(psi, axis=0)
    return psi


def dpsi_dx(cds, ex_args):
    free_oh = ex_args.get('free_oh', [])
    hb_oho = ex_args.get('hb_oho', [])
    bend_hoh = ex_args.get('bend_hoh', [])
    deuterated = ex_args.get('deuterated', False)
    psi_ref_spl, rbar_ref, sig_ref, rbar_hb_spl, sig_hb_spl = _get_splines(ex_args)

    cds = np.asarray(cds)
    crh = pv.ChainRuleHelper(cds, np)

    n_free, n_bnd, n_bend = len(free_oh), len(hb_oho), len(bend_hoh)
    n_factors = n_free + 2 * n_bnd + n_bend

    dpsi_dq = np.zeros((n_factors,len(cds)))
    d2psi_dq2 = np.zeros((n_factors,len(cds)))
    dint_dx = np.zeros((n_factors,) + cds.shape)
    d2int_dx2 = np.zeros((n_factors,) + cds.shape)

    row = 0
    for oh in free_oh:
        r = oh_dists(cds, oh)
        val = psi_ref_spl(r)
        dpsi_dq[row] = psi_ref_spl(r, 1) / val
        d2psi_dq2[row] = psi_ref_spl(r, 2) / val
        dr_dx = crh.dr_dx(oh)
        dint_dx[row] = dr_dx
        d2int_dx2[row] = crh.d2r_dx2(oh, dr_dx=dr_dx)
        row += 1

    for o_d, h_b, o_a in hb_oho:
        r = oh_dists(cds, [o_d, h_b])
        R = oh_dists(cds, [o_d, o_a])
        dr_dx = crh.dr_dx([o_d, h_b])
        d2r_dx2 = crh.d2r_dx2([o_d, h_b], dr_dx=dr_dx)
        dR_dx = crh.dr_dx([o_d, o_a])
        d2R_dx2 = crh.d2r_dx2([o_d, o_a], dr_dx=dR_dx)

        rbar_hb = rbar_hb_spl(R)
        drbar_dR = rbar_hb_spl(R, 1)
        d2rbar_dR2 = rbar_hb_spl(R, 2)
        sig_hb = sig_hb_spl(R)
        dsig_dR = sig_hb_spl(R, 1)
        d2sig_dR2 = sig_hb_spl(R, 2)

        N_hb, dN_dR, d2N_dR2 = hb_norm(sig_hb, sig_ref, dsig_dR, d2sig_dR2)
        dpsi_dq[row] = dN_dR / N_hb
        d2psi_dq2[row] = d2N_dR2 / N_hb
        dint_dx[row] = dR_dx
        d2int_dx2[row] = d2R_dx2
        row += 1

        xi = hb_xi(r, rbar_hb, sig_hb, rbar_ref, sig_ref)
        val_xi = psi_ref_spl(xi)
        dpsi_dq[row] = psi_ref_spl(xi, 1) / val_xi
        d2psi_dq2[row] = psi_ref_spl(xi, 2) / val_xi

        dxi_dr, dxi_dR, d2xi_drdR, d2xi_dR2 = hb_xi_derivs(
            r, rbar_hb, drbar_dR, d2rbar_dR2, sig_hb, dsig_dR, d2sig_dR2, sig_ref,
        )
        dint_dx[row] = dxi_dr[:,None,None] * dr_dx + dxi_dR[:,None,None] * dR_dx
        d2int_dx2[row] = (
            dxi_dr[:,None,None] * d2r_dx2
            + dxi_dR[:,None,None] * d2R_dx2
            + d2xi_dR2[:,None,None] * (dR_dx**2)
            + 2.0 * d2xi_drdR[:,None,None] * dr_dx * dR_dx
        )
        row += 1

    for hoh in bend_hoh:
        ang = bond_angle(cds, hoh)
        val_ang = angles(ang, deuterated=deuterated)
        dpsi_dq[row] = deriv_angles(ang, deuterated=deuterated) / val_ang
        d2psi_dq2[row] = sderiv_angles(ang, deuterated=deuterated) / val_ang

        ohs = [[hoh[1], hoh[0]], [hoh[1], hoh[2]]]
        cos_theta = np.cos(ang)
        dr_dxs = np.stack([crh.dr_dx(oh) for oh in ohs])
        d2r_dx2s = np.stack([crh.d2r_dx2(oh, dr_dx=dr_dxs[k]) for k, oh in enumerate(ohs)])

        dcth_dx = crh.dcth_dx(hoh, cos_theta=cos_theta, dr_da=dr_dxs[0], dr_dc=dr_dxs[1])
        dint_dx[row] = crh.dth_dx(
            hoh, cos_theta=cos_theta, dcth_dx=dcth_dx, dr_da=dr_dxs[0], dr_dc=dr_dxs[1],
        )
        d2int_dx2[row] = crh.d2th_dx2(
            hoh, cos_theta=cos_theta, dcth_dx=dcth_dx,
            dr_da=dr_dxs[0], dr_dc=dr_dxs[1],
            d2r_da2=d2r_dx2s[0], d2r_dc2=d2r_dx2s[1],
        )
        row += 1

    dp_dx = crh.dpsidx(dpsi_dq, dint_dx)
    grad = dpsi_dq[:,:,None,None] * dint_dx
    lap = d2psi_dq2[:,:,None,None] * (dint_dx**2) + dpsi_dq[:,:,None,None] * d2int_dx2
    d2p_dx2 = np.sum(lap, axis=0) + (dp_dx**2 - np.sum(grad**2, axis=0))
    return dp_dx, d2p_dx2
