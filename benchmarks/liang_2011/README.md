# Liang et al. (2011): infinite periodic PCSELs

Band-edge frequency and radiation loss against the coupled-wave curves in [arXiv:1107.1772v1](https://arxiv.org/pdf/1107.1772), for circular, equilateral and right-isosceles holes.

```sh
python -m benchmarks.liang_2011.run > liang.csv
python -m benchmarks.liang_2011.tracking > tracking.csv
python -m benchmarks.liang_2011.offset > offset.csv
```

- All 18 points of the fill-factor sweep agree within the reading error of ±0.0002 in ωa/(2πc) and ±6 cm⁻¹.
- **Frequencies sit slightly above the paper's,** by 0.00009 in Fig. 6 at every cutoff and by 0.00006–0.00019 in Fig. 8, most for small holes. The likely cause is that the paper takes the effective index at one wavelength for all devices, while Caladan takes it at each Bragg frequency. A wavelength of 976 nm, fitted to Fig. 6, removes that offset and leaves 0.00003 or less in Fig. 8 without another fit. The paper does not state this.
- `run.py` converts detuning with the effective index, as in Eq. 20 of the paper. Caladan itself uses the group index, which [RCWA](../rcwa) supports.
- Labels A to D follow frequency. With right isosceles holes, the bright modes swap order between fill factors of 0.20 and 0.22, so C and D exchange labels. [tracking.csv](tracking.csv) follows each mode through the crossing.

[results.csv](results.csv) holds the saved run. Paper values were read from the filled CWT markers in Figs. 6–8. [digitized.csv](digitized.csv) holds finer readings of the lines in Figs. 6(b) and 8, good to about ±0.00002 and ±0.00006, and [offset.csv](offset.csv) compares them.
