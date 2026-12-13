import torch


def bond_angle(vec_BA, vec_BC, r_BA=None, r_BC=None, calc_derivs=False):
    """calculate bond angle ABC. optional cartesian derivatives"""
    if r_BA is None:
        r_BA = torch.linalg.norm(vec_BA, dim=-1, keepdim=True) + 1e-14
    else:
        r_BA = r_BA[...,None] if r_BA.ndim == vec_BA.ndim - 1 else r_BA
    if r_BC is None:
        r_BC = torch.linalg.norm(vec_BC, dim=-1, keepdim=True) + 1e-14
    else:
        r_BC = r_BC[...,None] if r_BC.ndim == vec_BC.ndim - 1 else r_BC

    unit_BA, unit_BC = vec_BA / r_BA, vec_BC / r_BC
    c = torch.clamp(torch.sum(unit_BA * unit_BC, dim=-1, keepdim=True), -0.9999, 0.9999) # cos(theta)
    theta = torch.acos(c)
    if not calc_derivs:
        return theta.squeeze(-1)

    # cartesian derivatives
    s = torch.clamp(torch.sqrt(1.0 - c**2), min=1e-14) # sin(theta)
    dth_dA = -(unit_BC - c * unit_BA) / (r_BA * s)
    dth_dC = -(unit_BA - c * unit_BC) / (r_BC * s)
    dth_dB = -(dth_dA+dth_dC)

    d2th_dA2 = -2.0 * (dth_dA * unit_BA) / r_BA - (c/s) * (dth_dA**2) + (c / (r_BA**2 * s)) * (1.0 - unit_BA**2)
    d2th_dC2 = -2.0 * (dth_dC * unit_BC) / r_BC - (c/s) * (dth_dC**2) + (c / (r_BC**2 * s)) * (1.0 - unit_BC**2)
    d2th_dAC = -(unit_BA * dth_dC) / r_BA - (c/s) * (dth_dA * dth_dC) - (1.0 - unit_BC**2) / (r_BA * r_BC * s)
    d2th_dB2 = d2th_dA2 + d2th_dC2 + 2.0 * d2th_dAC
    return theta, dth_dA, dth_dB, dth_dC, d2th_dA2, d2th_dB2, d2th_dC2


def _bend_grad_lap(W, dW, d2W, chi, dth, dth_dx, d2th_dx2, alpha_ref, Phi):
    """evaluate internal coordinate derivatives of local HOH bend wfn PhiHOH"""
    d_chi = (-alpha_ref * dth) * chi * dth_dx
    d2_chi = -alpha_ref * (1.0 - alpha_ref * (dth**2)) * chi * (dth_dx**2) + (-alpha_ref * dth) * chi * d2th_dx2
    grad = ((chi-1.0) * dW + W * d_chi) / Phi 
    lap = ((chi-1.0) * d2W + W * d2_chi + 2.0 * dW * d_chi) / Phi
    return grad, lap


def eval_psi_hoh(cds, cond, calc_derivs=False, acc=None, nbrs=None):
    """evaluate PsiOH values. optional cartesian derivatives"""
    w = cds.shape[0]
    h_atoms, o_atoms = cond['h_atoms'], cond['o_atoms']
    N_H, N_O = len(h_atoms), len(o_atoms)

    h_cds, o_cds = cds[:,h_atoms,:], cds[:,o_atoms,:]
    beta_cov, gamma, alpha_ref = cond['beta_cov'], cond['gamma'], cond['alpha_ref']
    a, b = cond['Ha'], cond['Hb']

    # fill Pcov for all O atoms
    r_all, unit_OH, hess_OH, topk, P_cov = nbrs
    P_cov_all = cds.new_zeros((w,N_H,N_O)).scatter_(-1, topk.indices, P_cov)

    if calc_derivs:
        dPcov_dxO_base = -beta_cov * P_cov_all[:,:,:,None] * unit_OH
        dPcov_hess = -beta_cov * P_cov_all[:,:,:,None] * hess_OH
        P_sum = dPcov_dxO_base.sum(dim=2, keepdim=True)
        dPcov_gradsq = (beta_cov**2) * P_cov_all[:,:,:,None] * (unit_OH**2)
        dPcov_dxH = dPcov_dxO_base - P_cov_all[:,:,:,None] * P_sum
        d2Pcov_dxH2 = (
            dPcov_hess - P_cov_all[:,:,:,None] * dPcov_hess.sum(dim=2, keepdim=True)
            + dPcov_gradsq - P_cov_all[:,:,:,None] * dPcov_gradsq.sum(dim=2, keepdim=True)
            - 2.0 * P_sum * dPcov_dxH
        )
        d2Pcov_dxO2_base = (beta_cov**2)*P_cov_all[:,:,:,None]*(1.0 - 2.0*P_cov_all[:,:,:,None])*(unit_OH**2) + dPcov_hess

        dp_dx, sum_lap, sum_grad2 = acc
        N_hp = len(a)
        idx_a_global = torch.broadcast_to(h_atoms[a][None,:,None], (w,N_hp,3))
        idx_b_global = torch.broadcast_to(h_atoms[b][None,:,None], (w,N_hp,3))
        h_atoms_global = torch.broadcast_to(h_atoms[None,:,None], (w,N_H,3))
        o_arange = cond['o_arange']

    # calculate PsiHOH_o and optional derivatives for each O atom
    PsiHOH_list = []
    for o in range(N_O):
        r_vec_a, r_vec_b = h_cds[:,a,:] - o_cds[:,o,None,:], h_cds[:,b,:] - o_cds[:,o,None,:]
        r_a, r_b = r_all[:,a,o], r_all[:,b,o]

        ang = bond_angle(r_vec_a, r_vec_b, r_a, r_b, calc_derivs=calc_derivs)
        theta = ang[0] if calc_derivs else ang
        diff_th = theta - cond['theta_ref']
        chi_ref = torch.exp(-0.5 * alpha_ref * (diff_th**2))

        P_cov_o = P_cov_all[:,:,o]
        s = P_cov_o.sum(dim=1, keepdim=True)
        u = P_cov_o[:,a] + P_cov_o[:,b]
        W_bend = torch.exp(-gamma * ((u-2.0)**2 + (s-2.0)**2))

        if not calc_derivs:
            PsiHOH_list.append(torch.prod(W_bend * chi_ref + (1.0-W_bend), dim=1, keepdim=True))
            continue

        _, dth_dxHa, dth_dxOo, dth_dxHb, d2th_dxHa2, d2th_dxOo2, d2th_dxHb2 = ang
        W_bend = W_bend[:,:,None]
        coeff_s = (-2.0 * gamma * (s-2.0))[:,:,None]
        coeff_u = (-2.0 * gamma * (u-2.0))[:,:,None]
        PhiHOH = torch.clamp(W_bend * chi_ref + (1.0-W_bend), min=1e-35)

        ## accumulate cartesian H atom derivatives
        W_chi_m1 = (chi_ref-1.0) * W_bend / PhiHOH
        w_sum = W_chi_m1.sum(dim=1, keepdim=True)
        dP_H_o = dPcov_dxH[:,:,o,:]
        dp_dx.scatter_add_(1, h_atoms_global, (coeff_s * dP_H_o) * w_sum)
        sum_lap.scatter_add_(1, h_atoms_global, ((coeff_s * dP_H_o)**2 + coeff_s * d2Pcov_dxH2[:,:,o,:] - 2.0 * gamma * (dP_H_o**2)) * w_sum)
        sum_grad2.scatter_add_(1, h_atoms_global, ((coeff_s * dP_H_o)**2) * (W_chi_m1**2).sum(dim=1, keepdim=True))

        for h_idx, idx_global, dth_dh, d2th_dh2 in ((a, idx_a_global, dth_dxHa, d2th_dxHa2), (b, idx_b_global, dth_dxHb, d2th_dxHb2)):
            dP_h, d2P_h = dPcov_dxH[:,h_idx,o,:], d2Pcov_dxH2[:,h_idx,o,:]
            dW_dxH = W_bend * (coeff_s+coeff_u) * dP_h
            d2W_dxH2 = W_bend * (((coeff_s+coeff_u) * dP_h)**2 + (coeff_s+coeff_u) * d2P_h - 4.0 * gamma * (dP_h**2))

            grad_xH, lap_xH = _bend_grad_lap(W_bend, dW_dxH, d2W_dxH2, chi_ref, diff_th, dth_dh, d2th_dh2, alpha_ref, PhiHOH)
            grad_base = (coeff_s * dP_h) * W_chi_m1
            lap_base = ((coeff_s * dP_h)**2 + coeff_s * d2P_h - 2.0 * gamma * (dP_h**2)) * W_chi_m1

            dp_dx.scatter_add_(1, idx_global, grad_xH - grad_base)
            sum_lap.scatter_add_(1, idx_global, lap_xH - lap_base)
            sum_grad2.scatter_add_(1, idx_global, (grad_xH-grad_base) * (grad_xH+grad_base))

        ## accumulate cartesian O atom derivatives 
        mask_self = (o_arange == o)[None,None,:,None] # only O == o_idx contributes
        dPcov_dxO = dPcov_dxO_base * torch.where(mask_self, -(1.0-P_cov_o[:,:,None,None]), P_cov_o[:,:,None,None])
        d2Pcov_dxO2 = d2Pcov_dxO2_base * torch.where(mask_self, 1.0 - P_cov_o[:,:,None,None], -P_cov_o[:,:,None,None])

        ds_dxO, d2s_dxO2 = dPcov_dxO.sum(dim=1, keepdim=True), d2Pcov_dxO2.sum(dim=1, keepdim=True)
        du_dxO = dPcov_dxO[:,a,:,:] + dPcov_dxO[:,b,:,:]
        d2u_dxO2 = d2Pcov_dxO2[:,a,:,:] + d2Pcov_dxO2[:,b,:,:]

        dW_dxO = W_bend[:,:,:,None] * (coeff_u[:,:,:,None] * du_dxO + coeff_s[:,:,:,None] * ds_dxO)
        d2W_dxO2 = W_bend[:,:,:,None] * (
            (coeff_u[:,:,:,None] * du_dxO + coeff_s[:,:,:,None] * ds_dxO)**2
            + coeff_u[:,:,:,None] * d2u_dxO2 - 2.0 * gamma * (du_dxO**2)
            + coeff_s[:,:,:,None] * d2s_dxO2 - 2.0 * gamma * (ds_dxO**2)
        )
        dth_dxO = dth_dxOo[:,:,None,:] * mask_self.to(cds.dtype)
        d2th_dxO2 = d2th_dxOo2[:,:,None,:] * mask_self.to(cds.dtype)

        grad_xO, lap_xO = _bend_grad_lap(W_bend[:,:,:,None], dW_dxO, d2W_dxO2, chi_ref[:,:,:,None], diff_th[:,:,:,None], dth_dxO, d2th_dxO2, alpha_ref, PhiHOH[:,:,:,None])
        dp_dx[:,o_atoms,:] += grad_xO.sum(dim=1)
        sum_lap[:,o_atoms,:] += lap_xO.sum(dim=1)
        sum_grad2[:,o_atoms,:] += (grad_xO**2).sum(dim=1)

    if not calc_derivs:
        return torch.cat(PsiHOH_list, dim=1)
