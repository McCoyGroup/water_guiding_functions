# water_guiding_functions

GitHub repository for *"Modeling Wave Functions for Water in Hydrogen-Bonded Complexes"*. Contains trial wave functions for importance-sampled Diffusion Monte Carlo simulations of water and ion-water clusters in [PyVibDMC](https://github.com/rjdirisio/pyvibdmc).

## Repository Contents

### Adaptive Trial Wave Function
- `water_adapt_trlwfn.py` — PyVibDMC entrypoints (`trial_wavefunction`, `dpsi_dx`), GPU batching/compilation, and parameter setup
- `psi_oh.py` — OH stretch guiding function and derivatives
- `psi_hoh.py` — HOH bend guiding function and derivatives

### Static Trial Wave Function
- `water_static_trlwfn.py` — Fixed-topology OH stretch and HOH bend guiding function

### DVR Data (`dvr_files/`)
- `free_oh_wvfn_dense_g.npy`, `free_od_wvfn_dense_g.npy` — Free OH/OD 1D DVR wave functions
- `*_DVR_avgs.npz` — OO distance-dependent hydrogen-bonded OH stretch wave function averages and standard deviations

## Requirements

- [PyVibDMC](https://github.com/rjdirisio/pyvibdmc)
- `numpy`
- `scipy`
- `torch` (PyTorch 2.0+ required for CUDA-enabled GPU. Recommended for `water_adapt_trlwfn.py`)

## Usage

Example setup for OH<sup>−</sup>(H<sub>2</sub>O)<sub>2</sub>:

### Adaptive Trial Wave Function

```python
import pyvibdmc as pv

ex_args = {
    'o': [0, 3, 6],
    'h': [1, 2, 4, 5, 7],
    'bounds': [3.0, 3.4, 90, 110],   # [R_start (Å), R_end (Å), phi_start (deg), phi_end (deg)]
    'const': [5.0, 4.0, 8.0],   # [beta_cov (Bohr^-1), beta_acc (Bohr^-1), gamma]
    'K': 3,   # number of nearest O atoms per H atom (min(N_O, 4))
    'free_dvr': 'free_oh_wvfn_dense_g.npy',
    'hb_dvr': 'h7o4_DVR_avgs.npz',
    'deuterated': False,
}

imp_samp = pv.ImpSampManager(
    'trial_wavefunction',
    trial_directory,
    'water_adapt_trlwfn.py',
    pot_manager=pot_func,
    deriv_function='dpsi_dx',
    trial_kwargs=ex_args,
    deriv_kwargs=ex_args,
)
```

### Static Trial Wave Function

```python
import pyvibdmc as pv

ex_args = {
    'free_oh': [[0,2], [3,4], [6,7]],   # [[O,H]]
    'hb_oho': [[0,1,6], [3,5,6]],   # [[Od,H,Oa]]
    'bend_hoh': [[1,0,2], [4,3,5]],   # [[H,O,H]]
    'free_dvr': 'free_oh_wvfn_dense_g.npy',
    'hb_dvr': 'h7o4_DVR_avgs.npz',
    'deuterated': False,
}

imp_samp = pv.ImpSampManager(
    'trial_wavefunction',
    trial_directory,
    'water_static_trlwfn.py',
    pot_manager=pot_func,
    deriv_function='dpsi_dx',
    trial_kwargs=ex_args,
    deriv_kwargs=ex_args,
)
```
