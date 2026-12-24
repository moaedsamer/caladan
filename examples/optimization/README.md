# Search a triangular-hole cavity

```sh
OPENBLAS_NUM_THREADS=1 python -m examples.optimization.search
```

Run it from the repository root. It uses four processes and takes several minutes.

It maximizes the power loss margin of a 70 µm square cavity with the [Liang 2012 ET stack](../../benchmarks/liang_2012/device.py), over triangle side (160 to 200 nm) and patterned film thickness (90 to 150 nm), both rounded to 1 nm. The limits are examples:

- wavelength from 992 to 996 nm
- surface power loss of the lasing mode from 40 to 85 cm⁻¹
- triangle altitude and gap to the next triangle at least 100 nm

Bounded Nelder–Mead searches from three starts are compared with a grid of 10 nm by 15 nm steps. The search uses cutoff 10 and 32 sections, because 24 sections picked a different second mode.

## Result

| Start (nm) | Side, film (nm) | Search margin (cm⁻¹) | Refined margin (cm⁻¹) |
|---|---|---:|---:|
| Grid | 190, 90 | 37.00 | 35.07 ± 1.34 |
| 175, 100 | 195, 90 | 44.49 | 42.71 ± 1.28 |
| 185, 120 | 195, 90 | 44.49 | 42.71 ± 1.28 |
| 180, 140 | 180, 143 | 31.81 | Excluded: ambiguous mode match |

Finalists are solved again with 44 sections and the extrapolated cutoff, following both modes by field overlap. ± adds the changes in these steps to the solver's grid error. A design replaces the grid winner only if it gains more than both errors together. Here the gain is 7.64 and the errors add up to 2.62.

**The winner is hard to fabricate.** It sits on two limits, the 100 nm gap and the 90 nm film. Of its eight neighbors at ±2 nm, five pass with margins from 39.2 to 43.1 cm⁻¹. All three with a 197 nm side violate the gap. A 193 nm side passes at every thickness tested.

The starts reach two different optima, so a better design may exist. The errors are numerical and do not cover the model itself.
