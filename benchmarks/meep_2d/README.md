# Edge loss against Meep in 2D

Modes of finite square crystals of circular holes, from the four-wave equations of `solve_finite` and from [Meep](https://meep.readthedocs.io). In two dimensions no light leaves through a surface, so all loss is edge loss. The crystals are 30, 50 and 70 periods wide, with a filling fraction of 0.16 and a uniform medium of the average permittivity, 11, around them. The holes differ from the host by Δε = −5 or −2.5. The first gives κL of 2.6 to 6.2.

```sh
export OPENBLAS_NUM_THREADS=1
python -m benchmarks.meep_2d.simulate signals   # Meep, about 45 minutes on four cores
python -m benchmarks.meep_2d.compare signals    # about one minute
```

![Power of mode A in Meep and in the four-wave model](figure.svg)

Loss αL and overlap of the envelopes. Caladan has the exact band edges here:

| Δε | Periods | A, Caladan | A, Meep | Overlap | B, Caladan | B, Meep | Overlap | C, D, Caladan | C, D, Meep | Overlap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| −5 | 30 | 0.599 | 0.612 | 0.994 | 0.836 | 0.938 | 0.806 | 0.599 | 0.714 | 0.865 |
| −5 | 50 | 0.287 | 0.296 | 0.998 | 0.438 | 0.460 | 0.770 | 0.287 | 0.351 | 0.873 |
| −5 | 70 | 0.163 | 0.169 | 0.999 | 0.262 | 0.242 | 0.933 | 0.163 | 0.202 | 0.875 |
| −2.5 | 30 | 1.496 | 1.505 | 0.963 | 1.689 | 1.727 | 0.845 | 1.496 | 1.627 | 0.833 |
| −2.5 | 50 | 0.946 | 0.960 | 0.988 | 1.113 | 1.151 | 0.841 | 0.946 | 1.037 | 0.857 |
| −2.5 | 70 | 0.646 | 0.657 | 0.995 | 0.786 | 0.802 | 0.864 | 0.646 | 0.714 | 0.873 |

C, D is the member of the pair with the same envelope as A, `oo+` in the data. The member with one node, `oe`, is 3 to 10% too low in Caladan, with an overlap of 0.71 to 0.77.

- **Edge loss of mode A is right.** It is 0.6 to 3.5% too low, and its envelope overlaps with Meep by at least 0.96. It has the lowest loss of all modes in Meep, except at 30 periods with Δε = −2.5, where another is 1% lower.
- **Caladan underestimates the edge loss of C and D,** by 8 to 19%. Half the contrast gives half the error, at every size. So it comes from the coupled-wave approximation and not from the numbers.
- Detunings δL agree within 0.22, and those of mode A within 0.13.
- With the matrix from Fourier coefficients instead of the exact band edges, αL changes by at most 5% and δL by up to 0.55. Both are in [results.csv](results.csv).

## Fast modes

`solve_finite` finds an endless series of modes that vary fast across the cavity and pile up at one value ([#40](https://github.com/oakb1ack/caladan/issues/40)).

- **They exist in Meep, but do not pile up.** At 50 periods and Δε = −5, the series above C and D has δL = 7.23, 7.42, 7.72, 8.13, 8.66 and so on. Its loss rises from 0.35 to 0.63.
- The steps are 0.19, 0.49, 0.90 and 1.44. The detuning q²/2β that the four-wave equations leave out gives 0.19, 0.50, 0.94 and 1.51.
- [dispersion.csv](dispersion.csv) shows the same for an infinite crystal. One four-wave band stays flat across the cavity, while the exact one rises by q²/2β within 10%.
- No mode that alternates from cell to cell appears. Its q²/2β would shift it by 12% in frequency, far outside the band.
- Mode B lies among such modes. At 70 periods, its loss in Meep is uncertain by 0.03.

## Method

- Random sources excite the crystal with a short pulse. The script records the four waves in every cell and fits all decaying modes at once. `fit_error` is the largest change among four fits.
- From 16 to 32 pixels per period, αL changes by less than 1% and δL by at most 0.05. From 24 to 32, αL of mode A changes by 0.1%.
- An absorber of 1.5, 3 or 6 periods, or a run time of 1000 to 2200, changes αL by at most 0.0012.
- The frequency and loss are corrected for the slower waves on Meep's grid, which would shift δL by up to 2.8 and αL by about 2%.
- Twice the sections change αL in Caladan by at most 0.3%.
- **The 2D matrix has a term that Caladan does not.** It is the part of the field along G in the four Bragg orders, which Liang's model leaves out. Without it, C and D move down by a fifth of their detuning for Δε = −5. In a thin film the field also has a vertical part, and the same term there makes the agreement with [RCWA](../rcwa) worse.
