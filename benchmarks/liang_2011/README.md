# Liang et al. (2011): infinite periodic PCSELs

Band-edge frequency and radiation loss against the coupled-wave curves in [arXiv:1107.1772v1](https://arxiv.org/pdf/1107.1772), for circular, equilateral and right-isosceles holes.

```sh
python -m benchmarks.liang_2011.run > liang.csv
python -m benchmarks.liang_2011.tracking > tracking.csv
```

- All 18 points of the fill-factor sweep agree within the reading error of ±0.0002 in ωa/(2πc) and ±6 cm⁻¹.
- In the separate cutoff sweep, frequencies sit 0.000079–0.000104 above Fig. 6, beyond its ±0.00006 reading error. The cause is unresolved, and a larger cutoff does not remove it.
- Labels A to D follow frequency. With right isosceles holes, the bright modes swap order between fill factors of 0.20 and 0.22, so C and D exchange labels. [tracking.csv](tracking.csv) follows each mode through the crossing.

[results.csv](results.csv) holds the saved run. Paper values were read from the filled CWT markers in Figs. 6–8.
