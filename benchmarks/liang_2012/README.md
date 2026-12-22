# Liang et al. (2012): finite square-lattice PCSELs

Thresholds and beams of 70 µm cavities with circular (CC) and equilateral triangular (ET) holes, against [Opt. Express 20, 15945](https://doi.org/10.1364/OE.20.015945).

```sh
export OPENBLAS_NUM_THREADS=1
python -m benchmarks.liang_2012.refinement > benchmarks/liang_2012/refinement.csv
python -m benchmarks.liang_2012.thresholds > benchmarks/liang_2012/thresholds.csv
python -m benchmarks.liang_2012.beam > benchmarks/liang_2012/beam.csv
```

The recorded files come from Python 3.14.4, NumPy 2.5.5 and SciPy 1.18.1, with the paper's cutoff of 10. The tests regenerate the thresholds and compare them within 10⁻⁶.

Threshold αL on the paper's 14-section grid. α is an amplitude loss, half the power loss:

| Hole | | A | B | C | D |
|---|---|---:|---:|---:|---:|
| CC | Table 2 | 0.23 | 0.52 | 2.18 | 2.18 |
| CC | Caladan | 0.2283 | 0.5209 | 2.2219 | 2.2219 |
| ET | Table 2 | 0.43 | 0.57 | 2.08 | 2.01 |
| ET | Caladan | 0.4297 | 0.5649 | 1.9820 | 2.0523 |

- Modes A and B agree within 0.01. **Modes C and D are not reproduced.** On finer grids ET B moves to 0.011 below the table.
- The ET threshold order of A and B reverses between 70 and 150 µm, as in Fig. 5.
- Lateral and radiation losses sum to αL within 10⁻¹².
- Mode A gives a ring for CC (1.70° wide) and a single lobe for ET (1.21° × 1.26°). Both match the published patterns by eye. The paper reports about 1° without defining the width.
- The publisher PDF was inaccessible. Beam equations follow Y. Liang's [dissertation](https://repository.kulib.kyoto-u.ac.jp/server/api/core/bitstreams/afc11b0d-8eba-4c24-ab85-b616c19b5d45/content), Eqs. 3.20 and 4.24–4.26. Refraction at the exterior interfaces is not included.
