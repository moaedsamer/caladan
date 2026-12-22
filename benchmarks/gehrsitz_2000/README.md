# AlGaAs at 23 °C

[Gehrsitz et al. (2000)](https://doi.org/10.1063/1.373462) fit each sample separately in Table III and all compositions together in Table IV. Caladan uses the latter with the GaAs temperature terms from Table II, fit 2. It evaluates Eqs. 11–13 and 16 at 296.15 K. The photon energy must be at least 30 meV below both the direct gap in Eq. 14 and the fitted pole in Table IV.

The seven reference indices in [run.py](run.py) come from evaluating Eqs. 12–13 with the individual fits at the indicated wavelengths. The [results](results.csv) give the composition fit minus the individual fit. The largest absolute difference is 0.00444 at x = 0.865 and 1550 nm. Each difference is smaller than the sum of the two reported maximum deviations for that sample. This compares two fits to the same measurements. The limits give a scale for the comparison. Uncertainty in a new device depends on its materials and fabrication.

```sh
python -m benchmarks.gehrsitz_2000.run
python -m benchmarks gehrsitz_2000
```
