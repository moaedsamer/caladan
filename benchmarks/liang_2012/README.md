# Liang et al. (2012): finite square-lattice PCSELs

Thresholds and beams of 70 µm cavities with circular (CC) and equilateral triangular (ET) holes, against [Opt. Express 20, 15945](https://doi.org/10.1364/OE.20.015945).

```sh
export OPENBLAS_NUM_THREADS=1
python -m benchmarks.liang_2012.refinement > benchmarks/liang_2012/refinement.csv
python -m benchmarks.liang_2012.thresholds > benchmarks/liang_2012/thresholds.csv
python -m benchmarks.liang_2012.spectrum > benchmarks/liang_2012/spectrum.csv
python -m benchmarks.liang_2012.beam > benchmarks/liang_2012/beam.csv
python -m benchmarks.liang_2012.beam_figure > benchmarks/liang_2012/beam_figure.csv
```

The recorded files come from Python 3.14.4, NumPy 2.5.5 and SciPy 1.18.1, with the paper's cutoff of 10. The tests regenerate the thresholds and compare them within 10⁻⁶.

Threshold αL on the paper's 14-section grid. α is an amplitude loss, half the power loss:

| Hole | | A | B | C | D |
|---|---|---:|---:|---:|---:|
| CC | Table 2 | 0.23 | 0.52 | 2.18 | 2.18 |
| CC | Caladan | 0.2283 | 0.5209 | 2.2219 | 2.2219 |
| ET | Table 2 | 0.43 | 0.57 | 2.08 | 2.01 |
| ET | Caladan | 0.4297 | 0.5649 | 1.9820 | 2.0523 |

- Modes A and B agree within 0.01. **Modes C and D do not,** for the reasons below. On finer grids ET B moves to 0.011 below the table.
- The ET threshold order of A and B reverses between 70 and 150 µm, as in Fig. 5.
- Lateral and radiation losses sum to αL within 10⁻¹².
- The publisher PDF was inaccessible. The table is also in the thesis, as Table 4.2. Beam equations follow Y. Liang's [dissertation](https://repository.kulib.kyoto-u.ac.jp/server/api/core/bitstreams/afc11b0d-8eba-4c24-ab85-b616c19b5d45/content), Eqs. 3.20 and 4.24–4.26. Refraction at the exterior interfaces is not included.

## Beams of mode A

Cuts through Fig. 4.3(a, b) of the dissertation, the calculated patterns with both field components. [beam_digitized.csv](beam_digitized.csv) holds them and [beam_figure.csv](beam_figure.csv) compares them with Caladan on 14 sections.

| | Figure | Caladan |
|---|---:|---:|
| CC, intensity on the axis | 0.02–0.03 | 0 |
| CC, radius of the ring | 0.55–0.57° | 0.55° |
| CC, full width at half maximum | 1.68–1.70° | 1.70° |
| CC, largest side lobe | 0.10 | 0.10 |
| ET, full widths along x and y | 1.17–1.21° × 1.24° | 1.19° × 1.25° |
| ET, intensity on the axis | 0.84–0.91 | 0.79 |
| ET, peak of \|Ex\|² over \|Ey\|² | 0.32 | 0.32 |

- **The shapes match,** with an RMS difference of at most 0.026 of the peak in every cut. For CC, Ex and Ey each have two lobes, as in the figure.
- **The scale bar of the figure does not.** Side lobes of a 70 µm square must be λ/L = 0.81° apart. In the figure that is 0.47 of the bar labelled 1°, so the bar spans 1.7°. The table takes its angles from the side lobes. Fitting the scale to Caladan instead changes it by 0.1% for the CC map and up to 3% for the others, or 7% for the narrow Ey cut of ET along y. Why the bar is wrong is not known.
- **No width is about 1° for both beams.** The closest is the distance between the peaks of the ring, 1.10°. Read on the wrong bar, the ring is 0.98 to 1.00° wide at half maximum, which may be the 1° of the paper. The ET lobe is then 0.70° × 0.72°.
- The color bar turns colors into intensity. It has 64 steps, and only 0 and its maximum are labelled. The CC side lobes and the ratio of Ex to Ey match on a linear scale, so it is linear. Intensities are uncertain by 0.02, and by 0.07 on the steep axis of the ET beam, where the map and its inset differ by that much. Positions are uncertain by 0.05°.

## Modes C and D

Fig. 4.2(i) of the dissertation plots every ET mode as vector art. [digitized.csv](digitized.csv) holds its 163 markers and [spectrum.csv](spectrum.csv) compares them with Caladan. Caladan finds C and D as the modes with the largest overlap with the infinite ones.

| αL | CC C, D | ET C | ET D |
|---|---:|---:|---:|
| Table 2 | 2.18 | 2.08 | 2.01 |
| Marker in the figure at the mode that Caladan calls C or D | – | 1.950 | 2.024 |
| Caladan | 2.222 | 1.982 | 2.052 |
| Caladan with reflections | 2.177 | 1.939 | 2.015 |

- **For ET, the paper labels different modes.** Its arrows C and D point to the ends of two dense series, at 2.074 and 2.003. Caladan with reflections has the same series, ending at 2.068 and 1.992. Their fields change sign from cell to cell, so Caladan marks them as [unresolved](../../src/caladan/finite.py).
- **Reflections explain most of the rest.** With them, C and D are within 0.011 of the ET markers and CC is within 0.01 of the table. The RMS distance to well-separated markers halves, from 0.088 to 0.045. The thesis says it neglects reflections, so why they help is not known.
- The thesis model scatters once, so both rows of Caladan use `repeated=False`.
- Cutoffs of 5 and 20 change C and D by less than 0.005, but fit the figure worse than the paper's cutoff of 10.
- For the infinite ET device the thesis gives α of 12.35 and 0.82 cm⁻¹ for A and B. Caladan gives 12.71 and 0.84, or 12.64 and 0.86 with reflections. This 2 to 5% difference is not explained.
