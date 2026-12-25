# Refining triangular-hole resonances

Use the [band-edge geometry and installation](README.md#validity-range). Run with grcwa 0.1.2 and one BLAS thread per worker.

```sh
OPENBLAS_NUM_THREADS=1 python -m benchmarks.rcwa.weak > benchmarks/rcwa/weak.csv
```

Continue mode A at all five indices and B with air from the finest corresponding pole in [band_edges.csv](band_edges.csv). Drive and project onto the same four-wave amplitudes throughout a sequence. At each truncation, fit seven complex response samples across ±1.5 times the tabulated width, then center a second fit at the new frequency with a width of 1.5 times the pole half-width or 0.000002, whichever is larger. Frequencies use ωa/(2πc). Reject poles above the real axis or outside the sample window.

[Both fits](weak.csv) include the normalized least-squares residual and Q. Their difference tests sensitivity to fitting window. It cannot measure missing diffraction orders. Hold the sampled film at 600 × 600 pixels throughout. Requested orders of 197, 293, 397, 489 and 613 retain 193, 285, 385, 481 and 609 reciprocal vectors respectively in grcwa.

## How far the reference moves

| Hole index | Mode | Starting Q | Next Q | Finest Q | Last change | Conditional Q limits |
|---|---|---:|---:|---:|---:|---:|
| 1 | A | 2653 | 2571.89 | 2507.22 | −2.51% | 1991–2264 |
| 1 | B | 735900 | 731966 | 722884 | −1.24% | unresolved |
| 2 | A | 5945 | 5673.52 | 5485.08 | −3.32% | 4324–4948 |
| 2.5 | A | 10820 | 10496.9 | 10260.9 | −2.25% | 8807–9588 |
| 3 | A | 29520 | 29117.8 | 28801.7 | −1.09% | 26854–27901 |
| 3.3 | A | 100200 | 99852.1 | 99456.8 | −0.40% | 97021–98330 |

Air uses 397 → 489 → 613 requested orders, the other rows 197 → 293 → 397. Each window change shifts Q by less than 0.02%. The last order change is larger in every case.

For mode A, estimate truncation sensitivity under two candidate tails. If Q(N) = L + c N⁻ᵖ with N retained reciprocal vectors, the last two values give L = Q₂ + (Q₂ − Q₁) / ((N₂/N₁)ᵖ − 1). Use p = ½ and 1, corresponding to inverse radius and inverse area of the retained disk. The spread measures dependence on that assumption. It is neither a confidence interval nor a rigorous bound. The finest raw Q remains outside the two extrapolations. Treat these limits as provisional and exclude all six cases from precision claims until independently converged, including pixel refinement.

For air-hole B, Q rose from 544900 to 735900 in the earlier sweep, then decreased twice. The last decrease is larger than the preceding one. A single decaying tail is unjustified. At 613 requested orders, RCWA gives about 1.84 times Caladan's extrapolated Q of 393800. Varying the fitting window cannot explain that difference.
