import torch
from scipy.interpolate import CubicSpline


def make_spline(x, y, device):
    """make uniform-grid fp64 cubic spline tuple"""
    x_64 = torch.tensor(x, dtype=torch.float64, device=device)
    c_64 = torch.tensor(CubicSpline(x, y).c, dtype=torch.float64, device=device)
    x0 = float(x[0])
    inv_dx = 1.0 / float(x[1]-x[0])
    n = len(x) - 2
    return (x0, inv_dx, n, x_64, c_64)


def eval_spline(spl, xq, calc_derivs=True):
    """evaluate cubic spline polynomial"""
    x0, inv_dx, n, x_64, c_64 = spl
    in_dtype = xq.dtype
    xq_64 = xq.to(torch.float64)
    idx = torch.clamp(((xq_64-x0) * inv_dx).to(torch.int64), 0, n)
    dx = xq_64 - x_64[idx]
    c0, c1, c2, c3 = c_64[:,idx]
    val = ((c0 * dx + c1) * dx + c2) * dx + c3
    if not calc_derivs:
        return val.to(in_dtype)
    d1 = (3.0 * c0 * dx + 2.0 * c1) * dx + c2
    d2 = 6.0 * c0 * dx + 2.0 * c1
    return val.to(in_dtype), d1.to(in_dtype), d2.to(in_dtype)


def bond_dist(vec, dist=None):
    """calculate atom-atom distance and derivatives"""
    if dist is None:
        d = torch.linalg.norm(vec, dim=-1, keepdim=True) + 1e-14
    else:
        d = dist[...,None] if dist.ndim == vec.ndim - 1 else dist
    unit_vec = vec / d
    hess = (1.0 - unit_vec**2) / d
    return d, unit_vec, hess


def tanh_switch(x, center, width, sign, calc_derivs=False):
    """evaluate tanh switch funcs, for S_R and S_phi. optional derivatives"""
    T = torch.tanh((x-center) / width)
    S = 0.5 * (1.0 + sign * T)
    if not calc_derivs:
        return S
    sech2 = 1.0 - T**2
    return S, sign * (1.0 / (2.0 * width)) * sech2, -sign * (1.0 / (width**2)) * T * sech2


def fill_sym(pair_vals, K, Oi, Oj, fill=0.0):
    """put O-O pair values into symmetric (w,K,K) matrix"""
    w = pair_vals.shape[0]
    mat = pair_vals.new_zeros((w,K,K)) if fill == 0.0 else pair_vals.new_full((w,K,K), fill)
    mat[:,Oi,Oj] = pair_vals
    mat[:,Oj,Oi] = pair_vals
    return mat


def eval_hbond_oh(r, R_pairs, cond, calc_derivs=False):
    """evaluate h-bonded OH stretch model wfn vphi_hb. optional derivatives"""
    K, Oi, Oj = cond['K'], cond['Oi'], cond['Oj']
    rbar_ref, sig_ref = cond['rbar_ref'], cond['sigma_ref']

    if not calc_derivs:
        rbar_p = eval_spline(cond['rbar_hb_spl'], R_pairs, calc_derivs=False)
        sig_p = eval_spline(cond['sigma_hb_spl'], R_pairs, calc_derivs=False)
        rbar_hb = fill_sym(rbar_p, K, Oi, Oj, fill=rbar_ref)
        sig_hb = fill_sym(sig_p, K, Oi, Oj, fill=1.0)
        xi = (sig_ref / (sig_hb+1e-14)) * (r[:,:,None] - rbar_hb) + rbar_ref
        N_hb = torch.sqrt(sig_ref / (torch.abs(sig_hb)+1e-14))
        vphi_hb = N_hb * eval_spline(cond['psi_ref_spl'], xi, calc_derivs=False)
        return vphi_hb

    rbar_p, drbar_p, d2rbar_p = eval_spline(cond['rbar_hb_spl'], R_pairs)
    sig_p, dsig_p, d2sig_p = eval_spline(cond['sigma_hb_spl'], R_pairs)
    rbar_hb = fill_sym(rbar_p, K, Oi, Oj, fill=rbar_ref)
    sig_hb = fill_sym(sig_p, K, Oi, Oj, fill=1.0)
    drbar_dR, d2rbar_dR2 = fill_sym(drbar_p, K, Oi, Oj), fill_sym(d2rbar_p, K, Oi, Oj)
    dsig_dR, d2sig_dR2 = fill_sym(dsig_p, K, Oi, Oj), fill_sym(d2sig_p, K, Oi, Oj)

    abs_sig = torch.abs(sig_hb)
    r_diff = r[:,:,None] - rbar_hb
    xi = (sig_ref / (sig_hb+1e-14)) * r_diff + rbar_ref 
    N_hb = torch.sqrt(sig_ref / (abs_sig+1e-14))    

    vphi_hb_unnorm, dvphi_hb_unnorm, d2vphi_hb_unnorm = eval_spline(cond['psi_ref_spl'], xi)
    vphi_hb = N_hb * vphi_hb_unnorm

    # internal coordinate derivatives
    dxi_dr = sig_ref / (abs_sig+1e-14)
    sig_inv2 = sig_ref / (sig_hb**2 + 1e-14)
    dxi_dR = -sig_inv2 * dsig_dR * r_diff - dxi_dr * drbar_dR
    d2xi_drdR = -sig_inv2 * dsig_dR
    d2xi_dR2 = (
        2.0 * (sig_ref / (abs_sig**3 + 1e-14)) * (dsig_dR**2) * r_diff
        - sig_inv2 * d2sig_dR2 * r_diff + 2.0 * sig_inv2 * dsig_dR * drbar_dR - dxi_dr * d2rbar_dR2
    )
    inv_sig32 = torch.sqrt(sig_ref / (abs_sig**3 + 1e-14))
    dN_dR = -0.5 * inv_sig32 * dsig_dR
    d2N_dR2 = 0.75 * torch.sqrt(sig_ref / (abs_sig**5 + 1e-14)) * (dsig_dR**2) - 0.5 * inv_sig32 * d2sig_dR2

    dvphi_hb_dr = N_hb * dvphi_hb_unnorm * dxi_dr
    d2vphi_hb_dr2 = N_hb * d2vphi_hb_unnorm * (dxi_dr**2)
    dvphi_hb_dR = dN_dR * vphi_hb_unnorm + N_hb * dvphi_hb_unnorm * dxi_dR
    d2vphi_hb_drdR = (
        dN_dR * dvphi_hb_unnorm * dxi_dr
        + N_hb * (d2vphi_hb_unnorm * dxi_dr * dxi_dR + dvphi_hb_unnorm * d2xi_drdR)
    )
    d2vphi_hb_dR2 = (
        d2N_dR2 * vphi_hb_unnorm + 2.0 * dN_dR * dvphi_hb_unnorm * dxi_dR
        + N_hb * (d2vphi_hb_unnorm * (dxi_dR**2) + dvphi_hb_unnorm * d2xi_dR2)
    )
    return vphi_hb, dvphi_hb_dr, d2vphi_hb_dr2, dvphi_hb_dR, d2vphi_hb_drdR, d2vphi_hb_dR2


def eval_psi_oh(cds, cond, calc_derivs=False, acc=None, nbrs=None):
    """evaluate PsiOH values. optional cartesian derivatives"""
    from psi_hoh import bond_angle
    w = cds.shape[0]
    h_atoms, o_atoms = cond['h_atoms'], cond['o_atoms']
    N_H, K, N_pairs = len(h_atoms), cond['K'], cond['N_pairs']
    w_flat = w * N_H
    Oi, Oj, diag_k, pair_idx = cond['Oi'], cond['Oj'], cond['diag_k'], cond['pair_idx']
    I_K = torch.eye(K, device=cds.device, dtype=cds.dtype)
    J_K = 1.0 - I_K

    # get nearest-K O atoms per H atom and calculate internal coordinates (r,R,phi)
    h_cds = cds[:,h_atoms,:]
    _, unit_OH, hess_OH, topk, P_cov = nbrs

    batch_idx_flat = torch.repeat_interleave(torch.arange(w, device=cds.device), N_H)
    topK_o_atoms = o_atoms[topk.indices].reshape(w_flat,K)
    topK_o_cds = cds[batch_idx_flat[:,None],topK_o_atoms,:]

    r_vec = topK_o_cds - h_cds.reshape(w_flat,1,3)
    r = topk.values.reshape(w_flat,K)
    R_vec = topK_o_cds[:,Oj,:] - topK_o_cds[:,Oi,:]
    R_pairs = torch.linalg.norm(R_vec, dim=-1) + 1e-14

    r_vec_i, r_vec_j = r_vec[:,Oi,:], r_vec[:,Oj,:]
    r_i, r_j = r[:,Oi], r[:,Oj]
    if calc_derivs:
        phi_pairs, dphi_dOi, dphi_dH, dphi_dOj, d2phi_dOi2, d2phi_dH2, d2phi_dOj2 = bond_angle(r_vec_i, r_vec_j, r_i, r_j, calc_derivs=True)
        phi_pairs = phi_pairs.squeeze(-1)
    else:
        phi_pairs = bond_angle(r_vec_i, r_vec_j, r_i, r_j)

    # calculate PsiOH from splines and weights
    if calc_derivs:
        vphi_fr, dvphi_fr_dr, d2vphi_fr_dr2 = eval_spline(cond['psi_ref_spl'], r)
        vphi_hb, dvphi_hb_dr, d2vphi_hb_dr2, dvphi_hb_dR, d2vphi_hb_drdR, d2vphi_hb_dR2 = eval_hbond_oh(r, R_pairs, cond, calc_derivs=True)
        S_R_p, dSR_p, d2SR_p = tanh_switch(R_pairs, cond['a_R'], cond['b_R'], -1.0, calc_derivs=True)
        S_phi_p, dSphi_p, d2Sphi_p = tanh_switch(phi_pairs, cond['a_phi'], cond['b_phi'], 1.0, calc_derivs=True)
    else:
        vphi_fr = eval_spline(cond['psi_ref_spl'], r, calc_derivs=False)
        vphi_hb = eval_hbond_oh(r, R_pairs, cond, calc_derivs=False)
        S_R_p = tanh_switch(R_pairs, cond['a_R'], cond['b_R'], -1.0)
        S_phi_p = tanh_switch(phi_pairs, cond['a_phi'], cond['b_phi'], 1.0)

    S_R = fill_sym(S_R_p, K, Oi, Oj)
    S_phi = fill_sym(S_phi_p, K, Oi, Oj)
    beta_acc, beta_cov = cond['beta_acc'], cond['beta_cov']
    p_acc_vec = torch.exp(-beta_acc * r)
    P_acc = (p_acc_vec[:,None,:] / ((p_acc_vec[:,None,:] * J_K).sum(dim=-1, keepdim=True) + 1e-14)) * J_K
    W_hb = P_acc * S_R * S_phi
    PhiOH = (W_hb * vphi_hb).sum(dim=-1) + (1.0 - W_hb.sum(dim=-1)) * vphi_fr

    P_cov = P_cov.reshape(w_flat,K)
    PsiOH = (P_cov * PhiOH).sum(dim=-1)

    if not calc_derivs:
        return PsiOH.reshape(w,N_H)

    # internal coordinate derivatives of PsiOH
    vphi_delta = vphi_hb - vphi_fr[:,:,None]
    dSR_dR, d2SR_dR2 = fill_sym(dSR_p, K, Oi, Oj), fill_sym(d2SR_p, K, Oi, Oj)
    dSphi_dphi, d2Sphi_dphi2 = fill_sym(dSphi_p, K, Oi, Oj), fill_sym(d2Sphi_p, K, Oi, Oj)

    dPcov_dr = -beta_cov * P_cov[:,:,None] * (I_K - P_cov[:,None,:])
    W_dvphi_delta_dr = W_hb * (dvphi_hb_dr - dvphi_fr_dr[:,:,None])
    dPhiOH_dr = (
        dvphi_fr_dr[:,:,None] * I_K[None,:,:]
        + beta_acc * J_K[None,:,:] * (
            P_acc.transpose(1,2) * (W_hb * vphi_delta).sum(dim=-1, keepdim=True).transpose(1,2)
            - (W_hb * vphi_delta).transpose(1,2)
        )
        + I_K[None,:,:] * W_dvphi_delta_dr.sum(dim=-1, keepdim=True).transpose(1,2)
    )

    d2P_Phi = (beta_cov**2) * (
        torch.diag_embed(P_cov * (PhiOH - PsiOH[:,None]))
        - P_cov[:,:,None] * P_cov[:,None,:] * (PhiOH[:,:,None] + PhiOH[:,None,:] - 2.0 * PsiOH[:,None,None])
    )
    g = P_cov[:,:,None] * (W_hb * vphi_delta)
    Pcov_Whb_vpdelt = P_cov[:,:,None] * (W_hb * vphi_delta)
    g_sum = g.sum(dim=-1, keepdim=True)
    g_P_T = torch.matmul(g.transpose(1,2), P_acc)
    d2W_vphi_delta_rr = (beta_acc**2) * (
        torch.diag_embed((g - P_acc * g_sum).sum(dim=1))
        - g_P_T - g_P_T.transpose(1,2)
        + 2.0 * torch.matmul((P_acc * g_sum).transpose(1,2), P_acc)
    )
    diag_rr = torch.diag_embed(
        P_cov * (1.0 - W_hb.sum(dim=-1)) * d2vphi_fr_dr2
        + (P_cov[:,:,None] * W_hb * d2vphi_hb_dr2).sum(dim=-1)
    )
    
    cross_rr = beta_acc * P_cov[:,:,None] * J_K[None,:,:] * (P_acc * W_dvphi_delta_dr.sum(dim=-1, keepdim=True) - W_dvphi_delta_dr)
    dP_dPhi = torch.einsum('wpi,wqi->wpq', dPcov_dr, dPhiOH_dr)
    grad2_rr = d2P_Phi + dP_dPhi + dP_dPhi.transpose(1,2) + diag_rr + d2W_vphi_delta_rr + cross_rr + cross_rr.transpose(1,2)

    dPhiOH_dR = r.new_zeros((w_flat,N_pairs,K))
    dPhiOH_dphi = r.new_zeros((w_flat,N_pairs,K))
    grad2_rR = r.new_zeros((w_flat,K,N_pairs))
    grad2_rphi = r.new_zeros((w_flat,K,N_pairs))
    diag_RR = r.new_zeros((w_flat,N_pairs))
    diag_Rphi = r.new_zeros((w_flat,N_pairs))
    diag_phiphi = r.new_zeros((w_flat,N_pairs))

    for d, a in ((Oi, Oj), (Oj, Oi)):
        P_acc_da, W_hb_da, vphi_del_da = P_acc[:,d,a], W_hb[:,d,a], vphi_delta[:,d,a]
        S_R_da, dSR_da, S_phi_da, dSphi_da = S_R[:,d,a], dSR_dR[:,d,a], S_phi[:,d,a], dSphi_dphi[:,d,a]
        dvphi_R_da, P_cov_d = dvphi_hb_dR[:,d,a], P_cov[:,d]

        dW_dR = P_acc_da * dSR_da * S_phi_da
        dW_dphi = P_acc_da * S_R_da * dSphi_da
        dPhiOH_dR[:,pair_idx,d] = dW_dR * vphi_del_da + W_hb_da * dvphi_R_da
        dPhiOH_dphi[:,pair_idx,d] = dW_dphi * vphi_del_da

        e_d, e_a = I_K[:,d].T, I_K[:,a].T
        dP_dr_da = beta_acc * P_acc_da[:,:,None] * (P_acc[:,d,:]-e_a) * (1.0-e_d)
        dW_dr_da = beta_acc * W_hb_da[:,:,None] * (P_acc[:,d,:]-e_a) * (1.0-e_d)

        grad2_rR += (P_cov_d[:,:,None] * dP_dr_da * (dSR_da * S_phi_da * vphi_del_da)[:,:,None]).transpose(1,2)
        grad2_rR += (P_cov_d[:,:,None] * dW_dr_da * dvphi_R_da[:,:,None]).transpose(1,2)

        dvphi_delta_dr = dvphi_hb_dr[:,d,a] - dvphi_fr_dr[:,d]
        grad2_rR[:,d,pair_idx] += P_cov_d * (W_hb_da * d2vphi_hb_drdR[:,d,a] + dW_dR * dvphi_delta_dr)

        grad2_rphi += (P_cov_d[:,:,None] * dP_dr_da * (S_R_da * dSphi_da * vphi_del_da)[:,:,None]).transpose(1,2)
        grad2_rphi[:,d,pair_idx] += P_cov_d * dW_dphi * dvphi_delta_dr

        diag_RR += P_cov_d * (P_acc_da * d2SR_dR2[:,d,a] * S_phi_da * vphi_del_da + W_hb_da * d2vphi_hb_dR2[:,d,a] + 2.0 * dW_dR * dvphi_R_da)
        diag_Rphi += P_cov_d * (P_acc_da * dSR_da * dSphi_da * vphi_del_da + dW_dphi * dvphi_R_da)
        diag_phiphi += P_cov_d * P_acc_da * S_R_da * d2Sphi_dphi2[:,d,a] * vphi_del_da

    grad2_rR += torch.einsum('wpi,wqi->wpq', dPcov_dr, dPhiOH_dR)
    grad2_rphi += torch.einsum('wpi,wqi->wpq', dPcov_dr, dPhiOH_dphi)

    grad_q = torch.cat([
        (dPcov_dr * PhiOH[:,None,:]).sum(dim=-1) + (P_cov[:,None,:] * dPhiOH_dr).sum(dim=-1),
        (P_cov[:,None,:] * dPhiOH_dR).sum(dim=-1),
        (P_cov[:,None,:] * dPhiOH_dphi).sum(dim=-1),
    ], dim=-1)

    idx_r, idx_R, idx_phi = K, K + N_pairs, K + 2 * N_pairs
    grad2_q = r.new_zeros((w_flat,idx_phi,idx_phi))
    grad2_q[:,0:idx_r,0:idx_r] = grad2_rr
    grad2_q[:,0:idx_r,idx_r:idx_R] = grad2_rR
    grad2_q[:,idx_r:idx_R,0:idx_r] = grad2_rR.transpose(1,2)
    grad2_q[:,0:idx_r,idx_R:idx_phi] = grad2_rphi
    grad2_q[:,idx_R:idx_phi,0:idx_r] = grad2_rphi.transpose(1,2)
    R_diag, phi_diag = idx_r + pair_idx, idx_R + pair_idx
    grad2_q[:,R_diag,R_diag] = diag_RR
    grad2_q[:,R_diag,phi_diag] = diag_Rphi
    grad2_q[:,phi_diag,R_diag] = diag_Rphi
    grad2_q[:,phi_diag,phi_diag] = diag_phiphi

    # internal PsiOH derivatives -> cartesian O/H atom derivatives
    PsiOH = torch.clamp(PsiOH, min=1e-35)
    dPsiOH_dq = grad_q / PsiOH[:,None]
    d2PsiOH_dq2 = grad2_q / PsiOH[:,None,None]
    dp_dx, sum_lap, sum_grad2 = acc

    gather_idx = topk.indices[...,None].expand(-1, -1, -1, 3)
    unit_r = -torch.gather(unit_OH, 2, gather_idx).reshape(w_flat,K,3)
    hess_r = torch.gather(hess_OH, 2, gather_idx).reshape(w_flat,K,3)
    _, unit_R, hess_R = bond_dist(R_vec, R_pairs)

    ## build jacobian and hessian blocks for top-K O atoms
    Jac_O_r = r.new_zeros((w_flat,K,K,3))
    Jac_O_r[:,diag_k,diag_k,:] = unit_r
    Jac_O_R = r.new_zeros((w_flat,K,N_pairs,3))
    Jac_O_R[:,Oi,pair_idx,:], Jac_O_R[:,Oj,pair_idx,:] = -unit_R, unit_R
    Jac_O_phi = r.new_zeros((w_flat,K,N_pairs,3))
    Jac_O_phi[:,Oi,pair_idx,:], Jac_O_phi[:,Oj,pair_idx,:] = dphi_dOi, dphi_dOj
    Jac_O = torch.cat([Jac_O_r, Jac_O_R, Jac_O_phi], dim=2)

    Hess_O_r = r.new_zeros((w_flat,K,K,3))
    Hess_O_r[:,diag_k,diag_k,:] = hess_r
    Hess_O_R = r.new_zeros((w_flat,K,N_pairs,3))
    Hess_O_R[:,Oi,pair_idx,:], Hess_O_R[:,Oj,pair_idx,:] = hess_R, hess_R
    Hess_O_phi = r.new_zeros((w_flat,K,N_pairs,3))
    Hess_O_phi[:,Oi,pair_idx,:], Hess_O_phi[:,Oj,pair_idx,:] = d2phi_dOi2, d2phi_dOj2
    Hess_O = torch.cat([Hess_O_r, Hess_O_R, Hess_O_phi], dim=2)

    ## cartesian O atom derivatives
    grad_xO = torch.einsum('wm,woma->woa', dPsiOH_dq, Jac_O)
    term2_O = torch.einsum('wm,woma->woa', dPsiOH_dq, Hess_O)
    term1_O = torch.einsum('woma,wmn,wona->woa', Jac_O, d2PsiOH_dq2, Jac_O)

    batch_idx_O = torch.repeat_interleave(batch_idx_flat, K)
    target_O = topK_o_atoms.flatten()
    grad_xO_flat = grad_xO.flatten(0,1)
    dp_dx.index_put_((batch_idx_O, target_O), grad_xO_flat, accumulate=True)
    sum_lap.index_put_((batch_idx_O, target_O), (term1_O+term2_O).flatten(0,1), accumulate=True)
    sum_grad2.index_put_((batch_idx_O, target_O), grad_xO_flat**2, accumulate=True)

    ## cartesian H atom derivatives
    dPsiOH_dr, dPsiOH_dphi = dPsiOH_dq[:,0:idx_r], dPsiOH_dq[:,idx_R:idx_phi]
    grad_xH = torch.einsum('wm,wma->wa', dPsiOH_dr, -unit_r) + torch.einsum('wm,wma->wa', dPsiOH_dphi, dphi_dH)
    term2_H = torch.einsum('wm,wma->wa', dPsiOH_dr, hess_r) + torch.einsum('wm,wma->wa', dPsiOH_dphi, d2phi_dH2)
    term1_H = (
        torch.einsum('wma,wmn,wna->wa', -unit_r, d2PsiOH_dq2[:,0:idx_r,0:idx_r], -unit_r)
        + 2.0 * torch.einsum('wma,wmn,wna->wa', -unit_r, d2PsiOH_dq2[:,0:idx_r,idx_R:idx_phi], dphi_dH)
        + torch.einsum('wma,wmn,wna->wa', dphi_dH, d2PsiOH_dq2[:,idx_R:idx_phi,idx_R:idx_phi], dphi_dH)
    )
    
    target_H = torch.tile(h_atoms, (w,))
    dp_dx.index_put_((batch_idx_flat, target_H), grad_xH, accumulate=True)
    sum_lap.index_put_((batch_idx_flat, target_H), term1_H + term2_H, accumulate=True)
    sum_grad2.index_put_((batch_idx_flat, target_H), grad_xH**2, accumulate=True)
