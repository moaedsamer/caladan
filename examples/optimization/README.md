# Search a triangular-hole cavity

```sh
OPENBLAS_NUM_THREADS=1 python -m examples.optimization.search
```

Run it from the repository root. It uses four processes and takes a few minutes.

It maximizes the power loss margin of a 70 µm square cavity with the [Liang 2012 ET stack](../../benchmarks/liang_2012/device.py), over triangle side (160 to 200 nm) and patterned film thickness (90 to 150 nm), both rounded to 1 nm. The limits are examples:

- wavelength from 992 to 996 nm
- surface power loss of the lasing mode from 40 to 85 cm⁻¹
- triangle altitude and gap to the next triangle at least 100 nm

Bounded Nelder–Mead searches from three starts are compared with a grid of 10 nm by 15 nm steps.

## Result

| Start (nm) | Side, film (nm) | Margin (cm⁻¹) | Gain over the grid (cm⁻¹) |
|---|---|---:|---:|
| Grid | 170, 90 | 18.87 | |
| 175, 100 | 168, 101 | 25.67 | 6.80 ± 1.19 |
| 185, 120 | 167, 95 | 25.57 | 6.69 ± 1.15 |
| 180, 140 | 167, 94 | 25.30 | 6.42 ± 1.13 |

Margins are for 44 sections. The error of a gain adds its change from 32 sections, its change to a plain cutoff of 20 and the solver's grid errors. The cutoff alone moves each margin by about 13 cm⁻¹, but all designs together. A design replaces the grid winner only if it gains more than its error.

- **The three starts reach different designs of nearly equal margin.** Their differences are below the numerical error, so any of them could be the best.
- **The winner is hard to fabricate.** It sits at the lower limits of surface loss and wavelength. Of its eight neighbors at ±2 nm, only one meets every limit.
- A second region that meets the limits, near 185 nm and 90 nm, has a margin of 17 cm⁻¹.
- The errors are numerical and do not cover the model itself.
