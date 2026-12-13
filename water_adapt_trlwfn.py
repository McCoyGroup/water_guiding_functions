import math
import numpy as np
import pyvibdmc as pv
import torch

from psi_hoh import eval_psi_hoh
from psi_oh import bond_dist, eval_psi_oh, make_spline

"""
`ex_args` (dict) keys:
  - 'h' (list[int]): atom indices of all H (or D) atoms
  - 'o' (list[int]): atom indices of all O atoms
  - 'bounds' (list[float]): switching region bounds [R_start, R_end, phi_start, phi_end] (Angstroms, degrees)
  - 'const' (list[float]): exp decay constants [beta_cov (bohr-1), beta_acc (bohr-1), gamma]
  - 'K' (int): number of nearest O atoms considered dynamically per H atom
  - 'free_dvr' (str): path to .npy DVR file for free OH wfn
  - 'hb_dvr' (str): path to .npz DVR file containing 'oo', 'avg' (rbar_hb), 'std' (sigma_hb) for h-bonded OH wfn
  - 'deuterated' (bool, optional): if True, uses D mass and DOD bend frequency (default False)
"""

WALKER_BATCH_SIZE = 8192
BUCKETS = (512, 1024, 2048, 4096, 8192)
COMPILE_MODE = 'reduce-overhead'  # options: 'reduce-overhead', 'cudagraphs', 'eager'
R_EQ = pv.Constants.convert(0.95783997, 'angstroms', to_AU=True)
THETA_REF = math.radians(104.5080029)

_CONDITIONS = {}


def init_conditions(ex_args, device=None, dtype=torch.float32):
    """build cached parameter/spline dictionary from ex_args."""
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    deut = ex_args.get('deuterated', False)
    inv_mh = 1.0 / pv.Constants.mass('D' if deut else 'H')
    inv_mo = 1.0 / pv.Constants.mass('O')
    theta_freq = pv.Constants.convert(1207.0 if deut else 1668.4590610594878, 'wavenumbers', to_AU=True)
    G_theta = 2.0 * (inv_mh + inv_mo * (1.0-math.cos(THETA_REF))) / (R_EQ**2)

    bounds = ex_args['bounds']
    R_start = pv.Constants.convert(float(bounds[0]), 'angstroms', to_AU=True)
    R_end = pv.Constants.convert(float(bounds[1]), 'angstroms', to_AU=True)
    phi_start = math.radians(float(bounds[2]))
    phi_end = math.radians(float(bounds[3]))

    const = ex_args['const']
    K = ex_args['K']
    h_atoms = torch.tensor(ex_args['h'], device=device, dtype=torch.int64)
    o_atoms = torch.tensor(ex_args['o'], device=device, dtype=torch.int64)
    Oi, Oj = torch.triu_indices(K, K, offset=1, device=device)
    Ha, Hb = torch.triu_indices(len(h_atoms), len(h_atoms), offset=1, device=device)

    psi_ref = np.load(ex_args['free_dvr'])
    hb_data = np.load(ex_args['hb_dvr'])
    rbar_ref = float(np.average(psi_ref[0], weights=psi_ref[1]))
    sigma_ref = float(np.sqrt(np.average(psi_ref[0]**2, weights=psi_ref[1]) - rbar_ref**2))
    N_pairs = K * (K-1) // 2

    return {
        'device': device,
        'dtype': dtype,
        'theta_ref': THETA_REF,
        'alpha_ref': theta_freq / G_theta,
        'h_atoms': h_atoms,
        'o_atoms': o_atoms,
        'beta_cov': float(const[0]),
        'beta_acc': float(const[1]),
        'gamma': float(const[2]),
        'a_R': 0.5 * (R_start+R_end),
        'b_R': abs(R_end-R_start) / 6.0,
        'a_phi': 0.5 * (phi_start+phi_end),
        'b_phi': abs(phi_end-phi_start) / 6.0,
        'K': K,
        'N_pairs': N_pairs,
        'Oi': Oi,
        'Oj': Oj,
        'diag_k': torch.arange(K, device=device),
        'pair_idx': torch.arange(N_pairs, device=device),
        'o_arange': torch.arange(len(o_atoms), device=device),
        'Ha': Ha,
        'Hb': Hb,
        'psi_ref_spl': make_spline(psi_ref[0], psi_ref[1], device),
        'rbar_hb_spl': make_spline(hb_data['oo'], hb_data['avg'], device),
        'sigma_hb_spl': make_spline(hb_data['oo'], hb_data['std'], device),
        'rbar_ref': rbar_ref,
        'sigma_ref': sigma_ref,
        'compile_mode': COMPILE_MODE,
        'cache': {},
    }

def hydrate_me(opts=None):
    border = "=" * 67
    _k = "\x54\x42"
    _p = (
        "7a7a7a7a7a7a7a7a7a7a7a6971687a0a28332937507a7a7a7a7a7a7a7a7a12157777777712777777771512507a7a7a7a7a7a7a7a"
        "7a757a067a7a7a7a7a7a7a757a067a7a7a7a7a7a7a1b3e3b2a2e332c3f7a1d2f333e33343d7a1c2f34392e3335347a1334332e33"
        "3b3633203f3e507a7a7a7a7a7a7a7a757a7a7a127a7a7a7a7a757a7a7a12507a7a7a7a7a7a7a757a7a7a7a7a1577777771777777"
        "1277157a7a7a7a7a7a7a7a7a7813372a28352c33293f767a3b3e3b2a2e767a352c3f283935373f7478507a7a7a7a7a7a757a7a7a"
        "74127d7a7a7a757a7a7a74777d507a7a7a7a7a127a74777d7a7a7a7a7a127a74127d507a7a7a7a1577127777777777777715"
    )
    body = (
        bytes(b ^ 0x5A for b in bytes.fromhex(_p)).decode()
        if (opts and opts.get(_k)) else
        "        .\n"
        "       / \\\n"
        "      /   \\      Adaptive Guiding Function Initialized\n"
        "     ( H2O )\n"
        "      `---'"
    )
    print(f"{border}\n{body}\n{border}", flush=True)

def _get_conditions(ex_args):
    key = (
        tuple(ex_args['h']), tuple(ex_args['o']),
        tuple(float(x) for x in ex_args['bounds']),
        tuple(float(x) for x in ex_args['const']),
        ex_args['K'], ex_args['free_dvr'], ex_args['hb_dvr'],
        ex_args.get('deuterated', False),
    )
    if key not in _CONDITIONS:
        cond = init_conditions(ex_args)
        _CONDITIONS[key] = cond
        hydrate_me(ex_args)
    return _CONDITIONS[key]


def _run_chunk(cond, key, fn, cds, batch_size):
    """execute function (eval_wavefunction or eval_derivatives) on a walker chunk"""
    mode = cond['compile_mode']
    if mode == 'eager' or mode is None or cds.device.type != 'cuda':
        return fn(cds)

    # pad walker chunk to smallest bucket >= total walker number (capped at batch_size)
    target = next((b for b in BUCKETS if len(cds) <= b <= batch_size), batch_size)
    if len(cds) < target:
        pad = cds[-1:].expand(target - len(cds), -1, -1)
        cds = torch.cat([cds, pad], dim=0)

    if mode == 'reduce-overhead':
        ckey = (key, target)
        if ckey not in cond['cache']:
            cond['cache'][ckey] = torch.compile(fn, mode='reduce-overhead')
        return cond['cache'][ckey](cds)

    if mode == 'cudagraphs':
        gkey = (key, target, cds.shape[1], cds.dtype)
        if gkey not in cond['cache']:
            static_in = cds.clone()
            for _ in range(3):
                fn(static_in)
            graph = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                static_out = fn(static_in)
            cond['cache'][gkey] = (graph, static_in, static_out)
        graph, static_in, static_out = cond['cache'][gkey]
        static_in.copy_(cds)
        graph.replay()
        return static_out


def _to_device_chunk(cds_chunk, cond, batch_size):
    """copy NumPy coordinate chunk to device"""
    if cond['device'] == 'cuda':
        pkey = ('pin_in', batch_size, cds_chunk.shape[1], cond['dtype'])
        if pkey not in cond['cache']:
            cond['cache'][pkey] = torch.empty((batch_size, cds_chunk.shape[1], 3), dtype=cond['dtype'], pin_memory=True)
        pin = cond['cache'][pkey][:len(cds_chunk)]
        pin.copy_(torch.from_numpy(cds_chunk))
        return pin.to(cond['device'], non_blocking=True)
    return torch.as_tensor(cds_chunk, dtype=cond['dtype'])


def trial_wavefunction(cds_np, ex_args, ret_pdt=True, batch_size=WALKER_BATCH_SIZE, cond=None):
    """PyVibDMC entrypoint returning trial wavefunction"""
    cond = _get_conditions(ex_args) if cond is None else cond
    fn = lambda x: eval_wavefunction(x, cond, ret_pdt=ret_pdt)
    n_total = len(cds_np)
    psi_out = None
    with torch.inference_mode():
        for start_w in range(0, n_total, batch_size):
            end_w = min(start_w + batch_size, n_total)
            cds = _to_device_chunk(cds_np[start_w:end_w], cond, batch_size) # pytorch tensor
            N_W = end_w - start_w
            psi = _run_chunk(cond, ('wfn', ret_pdt), fn, cds, batch_size)
            is_1d = ret_pdt or psi.ndim == 1
            psi_chunk = (psi[:N_W] if is_1d else psi[:,:N_W]).cpu().numpy()
            if psi_out is None:
                shape = (n_total,) if is_1d else (psi_chunk.shape[0], n_total)
                psi_out = np.empty(shape, dtype=cds_np.dtype)
            if is_1d:
                psi_out[start_w:end_w] = psi_chunk
            else:
                psi_out[:,start_w:end_w] = psi_chunk
    return psi_out


def dpsi_dx(cds_np, ex_args, batch_size=WALKER_BATCH_SIZE, cond=None):
    """PyVibDMC entrypoint returning dpsi_dx and d2psi_dx2"""
    cond = _get_conditions(ex_args) if cond is None else cond
    fn = lambda x: eval_derivatives(x, cond)
    n_total = len(cds_np)
    dp_out = np.empty_like(cds_np)
    d2p_out = np.empty_like(cds_np)
    with torch.inference_mode():
        for start_w in range(0, n_total, batch_size):
            end_w = min(start_w + batch_size, n_total)
            cds = _to_device_chunk(cds_np[start_w:end_w], cond, batch_size) # pytorch tensor
            N_W = end_w - start_w
            dp, d2p = _run_chunk(cond, 'derivs', fn, cds, batch_size)
            dp_out[start_w:end_w] = dp[:N_W].cpu().numpy()
            d2p_out[start_w:end_w] = d2p[:N_W].cpu().numpy()
    return dp_out, d2p_out


def _oh_neighbors(cds, cond, calc_derivs=False):
    """calculate all OH distances, topK nearest O idxs, and Pcov weights. once"""
    h_cds = cds[:,cond['h_atoms'],:]
    o_cds = cds[:,cond['o_atoms'],:]
    vec_OH = h_cds[:,:,None,:] - o_cds[:,None,:,:]
    if calc_derivs:
        r_all, unit_OH, hess_OH = bond_dist(vec_OH)
        r_all = r_all.squeeze(-1)
    else:
        r_all = torch.linalg.norm(vec_OH, dim=-1) + 1e-14
        unit_OH = hess_OH = None
    topk = torch.topk(r_all, cond['K'], dim=-1, largest=False)
    p_cov = torch.exp(-cond['beta_cov'] * topk.values)
    P_cov = p_cov / (p_cov.sum(dim=-1, keepdim=True) + 1e-14)
    return r_all, unit_OH, hess_OH, topk, P_cov


def eval_wavefunction(cds, cond, ret_pdt=True):
    """evaluate trial wavefunction"""
    nbrs = _oh_neighbors(cds, cond, calc_derivs=False)
    psi_all = [eval_psi_hoh(cds, cond, nbrs=nbrs).T, eval_psi_oh(cds, cond, nbrs=nbrs).T]
    psi = torch.cat(psi_all, dim=0)
    return torch.prod(psi, dim=0) if ret_pdt else psi


def eval_derivatives(cds, cond):
    """evaluate dpsi_dx and d2psi_dx2 for a walker batch"""
    nbrs = _oh_neighbors(cds, cond, calc_derivs=True)
    dp_dx = torch.zeros_like(cds)
    sum_lap = torch.zeros_like(cds)
    sum_grad2 = torch.zeros_like(cds)
    acc = (dp_dx, sum_lap, sum_grad2) # accumulates terms

    eval_psi_hoh(cds, cond, calc_derivs=True, acc=acc, nbrs=nbrs)
    eval_psi_oh(cds, cond, calc_derivs=True, acc=acc, nbrs=nbrs)

    d2p_dx2 = sum_lap + (dp_dx**2 - sum_grad2)
    return dp_dx, d2p_dx2
