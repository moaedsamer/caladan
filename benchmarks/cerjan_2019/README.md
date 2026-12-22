# Cerjan, Hsu and Rechtsman (2019): bound states from the environment

Radiative Q of one TE-like band of a slab (ε = 7, thickness 0.5a, hole radius 0.22a) between columns (ε = 12) above and below, against Fig. 1(c) of [arXiv:1901.07126](https://arxiv.org/pdf/1901.07126). This is a Meep reference. Caladan has no patterned claddings, off-Γ modes or per-channel radiation, so it is not compared.

![Q map and line cuts](figure.svg)

```sh
python -m benchmarks.cerjan_2019.run --output out
```

Add `--meep --processes 8` to rerun the FDTD, which needs Meep and takes about three hours on a 10-core desktop.

- The diagonal high-Q ridge matches: ky = 0.79 ± 0.01 at kx = 0.8, against 0.78 in the figure. It stays under each refinement.
- The boundary between two and one radiation channels is within 0.02 of the figure.
- Γ is bound.
- **The isolated state near (0, 0.2) is missing.** Q there is 4.7 × 10³ and falls smoothly, against 1.6 × 10⁶ in the figure. A peak appears if the columns have ε = 14 instead of 12. That shows the state is sensitive to the geometry, not why the paper differs. Nothing was tuned.
- **High Q is only a lower bound:** 5.6 × 10⁴ for most runs, so the figure's 10⁶–10⁷ cannot be checked.
- On kx = 0 above ky = 0.8, moving the absorber out by 1a raises Q from about 10⁴ to a lower bound. The map underestimates Q on such edges.
- Three of 441 map points overlap their neighbor by less than 0.9, so the band there may be misidentified.

## Method

- Wavevectors are in π/a, frequencies are a/λ.
- The columns are 0.46a along x and 0.23a along y, centered half a period from the holes in x and y. The paper does not state this; it was chosen to match the channel cutoffs and the bound state at Γ.
- The semi-infinite columns run 1a past the slab into a 4a absorber. PML is unstable here.
- Meep fields vary as exp(−2πi(f + iγ)t), so Q = f / (−2γ). A decay that changes the amplitude by under 1% over the run is reported as a lower bound.
- The band is followed from Γ by midplane Hz overlap between neighboring k points.
- Base runs use 20 pixels per a and 400 time units. The variations are 30 pixels, 1000 time units, 2a of padding and ε = 14 columns.

[map.csv](map.csv) and [studies.csv](studies.csv) hold every Harminv mode with its frequency and decay; `tracked` marks the followed band. [digitized.csv](digitized.csv) holds the figure readings.
