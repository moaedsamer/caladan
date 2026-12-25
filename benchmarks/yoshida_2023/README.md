# Coupling design of the 3 mm, 50 W PCSEL

[Yoshida et al., Nature 618, 727 (2023)](https://doi.org/10.1038/s41586-023-06059-8) describe their 3 mm devices by three numbers in cm⁻¹: R = 24, I = 14, μ = 44 for the continuous-wave device and 15, 25, 38 for the pulsed one. [Inoue et al., Nat. Commun. 13, 3262 (2022)](https://doi.org/10.1038/s41467-022-30910-7) derive the loss and margin that follow from them (Eqs. 17 and 18).

```sh
python -m benchmarks.yoshida_2023.run   # about a minute
```

| 3 mm square cavity | Continuous-wave | Pulsed |
|---|---:|---:|
| Loss of band A at Γ (cm⁻¹) | 3.44 | 14.69 |
| Lowest loss of the other bands (cm⁻¹) | 78.1 | 67.8 |
| Loss of the lasing mode, Caladan / Eq. 17 (cm⁻¹) | 4.81 / 4.39 | 16.25 / 15.48 |
| Margin, Caladan / Eq. 18 (cm⁻¹) | 1.70 / 2.88 | 1.49 / 3.75 |
| Width of the beam at 1/e², Caladan / measured | 0.036° / 0.05° | 0.033° / 0.045° |

- **R, I and μ do not fix the design.** κ1D − κ2D₋ and κ2D₊ decide how much the other bands lose, and the papers do not state them. They come from a hole geometry here.
- **A double lattice reaches both sets exactly.** The hole separation sets R, their size balance I and the cladding above the mirror μ, as the paper says. It takes an ellipse across the diagonal. With two circles, a band of the other symmetry loses only 0.1 cm⁻¹ and would lase.
- **The margin is lower than Eq. 18** because that formula holds for envelopes that vary along the mirror line y = x. There the loss of band A rises as it predicts (0.00877 against 0.00876 cm). Across the line it rises half as fast in the continuous-wave design and a seventh as fast in the pulsed one. [sizes.csv](sizes.csv) shows the same ratio of 0.6 up to 24 mm, so the open edges are not the cause. Another geometry with the same R, I and μ could behave differently.
- [margin.csv](margin.csv) maps the margin against R, I and μ with the other coefficients of the continuous-wave design. Smaller R raises it. I lowers it, which Eq. 18 leaves out.
- **Repeated scattering changes the picture.** The same holes then give band A a loss of 49 cm⁻¹ and a margin of 0.24 cm⁻¹ ([devices.csv](devices.csv)). The papers use one scattering, so their hole sizes would need another adjustment.
- The measured beams are above threshold, where the profile is flatter and heat distorts it. The calculation is for a square at threshold and the device is round.

**Assumed, because the papers do not state it:** lattice constant 276 nm, hole areas of 4% each, ellipse axis ratio 2.5, 150 nm patterned film, all layer thicknesses and indices, and an 8-pair mirror. See `run.py`.
