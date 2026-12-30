# sigma_RLT

Python code for estimating the dose uncertainty that radioligand therapy (RLT) can tolerate, by matching the tumour control probability (TCP) of RLT to that of external beam radiotherapy (EBRT) delivered under realistic geometric and dosimetric uncertainty.

## What the code does

Both treatments are given a population of 100,000 simulated patients, and the TCP distribution of each is compared.

**EBRT arm.** Each simulated patient receives a TCP from a voxel-level linear-quadratic (LQ) Poisson model. Three things vary between patients:

- Lesion position relative to the prostate capsule. This is a mixture: 58% abut the capsule, and 42% follow a truncated exponential distribution (decay constant 2.5 mm, maximum 10 mm).
- Geometric shift of the target relative to the dose distribution. This is half-normal, with a standard deviation given by the quadrature sum of the geometric uncertainty sources.
- Delivered dose fraction. This is normal, with a standard deviation given by the quadrature sum of the dosimetric uncertainty sources.

Dose outside the PTV follows a fitted biexponential penumbra. TCP is `exp(-sum(N_vox * S_vox))`, where `S` is the LQ surviving fraction `exp[-n(alpha*d + beta*d^2)]`.

**RLT arm.** The lesion receives a uniform dose drawn from `N(D, (sigma_RLT * D)^2)`, with no geometric component. TCP is `exp(-rho * V * S)`.

**Matching.** The code finds the `sigma_RLT` (1 SD, as % of prescribed dose) at which the sorted RLT TCP values best match the sorted EBRT TCP values. It minimises the mean squared error, using a coarse scan followed by Brent's bounded method.

The result is the RLT dose uncertainty that produces the same spread in TCP across patients as the EBRT uncertainty budget.

## Requirements

- Python 3.9 or later
- numpy, scipy, matplotlib (see `requirements.txt`)

```
pip install -r requirements.txt
```

Tested with Python 3.13, numpy 2.5, scipy 1.18 and matplotlib 3.11.

## Usage

```
python "TCP matching.py"
```

The script prints a summary table and saves `tcp_ebrt_rlt_sigma_match.png` and `.pdf` to the working directory. A full run takes a few minutes on a typical laptop, mostly in the sigma_RLT search.

All adjustable parameters are in a single block at the top of the script, between the banner comments. Nothing below the closing marker needs editing.

| Section | Parameters |
|---|---|
| 1. Radiobiology | `ALPHA`, `BETA`, `N_FRAC`, `D_PRESC` (Gy per fraction), `RHO` (clonogens per cc) |
| 2. Tumour geometry | `V_CC` (lesion volume, cc) |
| 3. Lesion position | `P_ABUT`, `LAM`, `D_MAX`, `PTV` (mm) |
| 4. EBRT uncertainty budgets | `GEO_BP`, `DOSE_BP`, `GEO_WC`, `DOSE_WC`: one entry per source, as 1 SD in mm (geometric) or % (dosimetric) |
| 5. Monte Carlo | `N_SAMPLES`, `RANDOM_SEED` |
| 6. Interpolation grid | `N_OFF`, `N_SFT`, `N_DOF` |
| 7. sigma_RLT search | `SIGMA_RLT_MAX`, `SIGMA_RLT_NPTS`, `BRENT_XTOL` |

Two uncertainty budgets are defined: best-practice (BP) and worst-case (BP and WC are the two columns in the output). To model a different centre or technique, edit the individual source values in Section 4.

## Default parameters and example output

Defaults: 36.25 Gy (7.25 Gy per fraction) in 5 fractions, 1 cc lesion, alpha = 0.15 Gy^-1, beta = 0.10 Gy^-2 (alpha/beta = 1.5 Gy), 10^7 clonogens per cc, 100,000 patients, seed 42.

| | Best-practice | Worst-case |
|---|---|---|
| Combined geometric uncertainty (1 SD) | 3.87 mm | 5.53 mm |
| Combined dosimetric uncertainty (1 SD) | 3.74% | 4.12% |
| EBRT mean TCP | 96.7% | 87.3% |
| Matched sigma_RLT | 16.3% (5.9 Gy) | 26.3% (9.5 Gy) |

These are the outputs of the default configuration, a single lesion with 5 fractions.

## Method notes

- The EBRT TCP surface is precomputed on a 3-D grid of (offset, shift, dose fraction) and interpolated for each patient. This avoids evaluating the voxel model 100,000 times. Increase `N_OFF`, `N_SFT`, `N_DOF` to check convergence.
- The RLT surviving fraction treats the total dose as `N_FRAC` equal fractions, `SF = exp[-(alpha*D + beta*D^2/n)]`. 
- TCP matching shows that two treatments have the same TCP distribution under the model. It is not proof of biological equivalence.

## References

- Nahum AE, Sanchez-Nieto B. Phys Med Biol 2001.
- Bentzen SM, Ritter M. Radiother Oncol 2005.
- Hanscheid H, et al. J Nucl Med 2018.
- van Herk M, et al. Int J Radiat Oncol Biol Phys 2000.

## Citation

If you use this code, please cite this repository. A `CITATION.cff` file can be added to provide a formal citation.

## Licence

This project is licensed under the MIT Licence. See the `LICENSE` file for details.

## Contact

J Simpson, Newcastle University, NSW, Australia  
john.simpson@newcastle.edu.au
