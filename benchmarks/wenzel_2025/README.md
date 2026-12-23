# Wenzel et al. (2025): coupling matrices, thresholds and linewidth

Caladan against [IEEE JQE 61(1), 2025](https://arxiv.org/pdf/2402.11246), which prints a full layer table and the 4 × 4 coupling matrices of two devices, with triangular air holes and InGaP features in GaAs. `layers.csv` holds Table I and `matrices.csv` Table IV.

```sh
python -m benchmarks.wenzel_2025.run
python -m benchmarks.wenzel_2025.thresholds
python -m benchmarks.wenzel_2025.linewidth
python -m benchmarks.wenzel_2025.hole_burning
```

## Coupling

| | Air, paper | Air, Caladan | InGaP, paper | InGaP, Caladan |
|---|---:|---:|---:|---:|
| Effective index | 3.328 | 3.3281 | 3.374 | 3.3739 |
| Active confinement | 0.014 | 0.0139 | 0.0099 | 0.0099 |
| Waveguide absorption (/cm) | 0.75 | 0.748 | 1.85 | 1.855 |
| Rx from Rx (/cm) | 776 − 206i | 761.4 − 206.1i | 50 − 14i | 49.1 − 14.4i |
| Rx from Sx (/cm) | −604 − 768i | −604.2 − 757.3i | −330 + 147i | −329.6 + 148.5i |
| Sx from Rx (/cm) | −197 + 704i | −197.0 + 693.4i | −306 − 133i | −304.9 − 133.5i |
| Rx from Ry (/cm) | 245 | 244.6 | 10 | 10.3 |
| Rx from Sy (/cm) | 286 + 47i | 287.6 + 46.2i | 27 + 9i | 26.9 + 9.3i |

- **Agreement:** no entry differs by more than 18 /cm (air) or 1.9 /cm (InGaP), which is 1.8% and 0.5% of the largest entry. All imaginary diagonals and the coupling between x and y waves agree within 2 /cm. Within the paper's rounding are the Rx–Ry type entries for air, and all coupling between x and y waves for InGaP.
- **Error in the paper:** both holes are symmetric under exchange of x and y, so the Rx and Ry blocks should be equal. The printed ones differ by up to 7 /cm for air. That is up to half of the difference to Caladan. The rest is unexplained.
- **Cutoff:** the paper states a cutoff of m² + n² ≤ 200. With a square cutoff of 14, which includes more orders, Caladan's diagonal is still 9% too low. The default sum, extrapolated to infinity, comes within 2%.
- **Repeated scattering:** the paper's model scatters once, so everything here uses `repeated=False`. The default of Caladan raises the diagonal for air from 761 to 959 /cm, and changes the lowest power loss of a 300 µm cavity from 24.3 to 22.0 /cm for air and from 29.3 to 30.2 /cm for InGaP.
- **Reflections:** without them, the imaginary diagonal would be 178 instead of 206 /cm for air.

The paper uses exp(+iωt), so its matrices are conjugated here. The directions of the waves and of the hole stay the same. The origin is read from its Fig. 1b, where the square around the triangle is centered in the cell. Nothing was fitted.

Layers 1 and 18 have a higher index than the mode and are replaced by the cladding next to them (#75).

## Threshold

Table III, for a side of 500 µm. The last column of each device takes the printed matrix instead of Caladan's.

| | Air, paper | Caladan | Printed matrix | InGaP, paper | Caladan | Printed matrix |
|---|---:|---:|---:|---:|---:|---:|
| Threshold gain (/cm) | 22.3 | 22.4 | 22.8 | 27.1 | 27.6 | 26.8 |
| Free-carrier loss (/cm) | 0.62 | 0.69 | 0.70 | 0.64 | 0.71 | 0.69 |
| Margin (/cm) | 2.3 | 2.33 | 2.28 | 1.5 | 1.96 | 2.08 |
| Density (10¹⁸ cm⁻³) | 2.8 | 2.82 | 2.84 | 4.1 | 4.12 | 4.01 |
| Current (A) | 0.65 | 0.649 | 0.657 | 1.12 | 1.148 | 1.101 |
| Wavelength shift (nm) | −1.53 | −1.52 | −1.53 | 1.60 | 1.61 | 1.60 |
| Far-field width | 0.15° | 0.149° | | 0.15° | 0.146° | |

`figure7.csv` holds the curves of Fig. 7, read from the vector graphics of the paper. From 150 to 800 µm, the threshold gain agrees within 2.1% and the efficiency within 0.008.

- **Free-carrier loss:** the paper's values lack the factor n_a/n_eff of its Eq. 70. With it they would be 0.69 and 0.70 /cm.
- **Coupling matrix:** the printed matrix does not reduce the error, because it is rounded to 1 /cm. Half of that on the diagonal moves the loss by 1 /cm.
- **The InGaP margin of the paper most likely belongs to a mode that its grid does not resolve.** On 20 × 20 cells, as in the paper, the next mode has a margin of 1.56 /cm at 1.45 nm. Its field changes sign from cell to cell (roughness 1.0), which the smooth intensity of Fig. 6 hides. The paper assigns this mode to band B, but Caladan's smooth band B mode has 3.3 /cm at 1.31 nm. The unresolved modes form a series without a gap, so Caladan's 1.96 /cm also depends on the limits in `FiniteMode.resolved`.

## Linewidth

`figures8-10.csv` holds the curves of Figs. 8 to 10 from the vector graphics, and `linewidth.csv` Caladan's values. Largest difference from 150 to 800 µm:

| | Air | InGaP | Air at 500 µm, paper | Caladan | InGaP at 500 µm, paper | Caladan |
|---|---:|---:|---:|---:|---:|---:|
| Linewidth × power (kHz W) | 3.9% | 3.9% | 1.42 | 1.44 | 1.94 | 2.02 |
| Emission into the mode (10¹¹ s⁻¹) | 1.2% | 0.9% | 2.30 | 2.31 | 2.34 | 2.36 |
| Inversion factor | 0.4% | 0.3% | 1.311 | 1.306 | 1.093 | 1.091 |
| Petermann factor | 0.2% | 0.1% | 1.013 | 1.014 | 1.029 | 1.029 |
| Effective Henry factor | 0.7% | 0.6% | 1.241 | 1.243 | 1.404 | 1.412 |

The linewidth is too large by the higher surface loss, emission and Henry factor together. The carriers are uniform, as in the paper.

## Spatial hole burning

The paper leaves this out, so these are predictions without a published value. The air device is pumped uniformly up to 1 kA/cm² with a diffusion coefficient of 10 cm²/s.

| Side (µm) | Threshold (A) | Second mode at (A) | Power there (W) | Smallest margin (/cm) |
|---:|---:|---:|---:|---:|
| 300 | 0.26 | above 0.9 | above 0.43 | 3.65 |
| 500 | 0.65 | above 2.5 | above 1.49 | 0.59 |
| 700 | 1.24 | above 4.9 | above 3.19 | 0.06 |
| 800 | 1.61 | 2.66 | 0.84 | 0 |
| 900 | 2.02 | 2.76 | 0.57 | 0 |
| 1000 | 2.49 | 3.10 | 0.46 | 0 |

A larger cavity gives more power at the same current density until its margin is too small to survive the hole. With 42 instead of 28 sections, the limit at 800 µm falls to 2.57 A and 0.77 W, and at 1000 µm to 3.08 A and 0.45 W. Twice the diffusion changes nothing here, because the hole is far wider than the diffusion length.
