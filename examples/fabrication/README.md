# Fabrication spread across devices

```sh
OPENBLAS_NUM_THREADS=1 python -m examples.fabrication.tolerances
```

Run it from the repository root. It uses four processes and takes about a minute.

It varies the [Liang 2012 ET stack](../../benchmarks/liang_2012/device.py) in a 70 µm square cavity. Triangle side (±3 nm), etch depth (±4 nm) and active layer thickness (±2 nm) deviate independently and uniformly. These ranges are examples. Every cell of a device has the same deviations, so hole-to-hole disorder is left out. A deeper etch replaces GaAs below the patterned film.

The 64 devices come from a Sobol sequence, and the first 32 check convergence. Field overlap with the nominal device tells whether another mode starts to lase.

## Result

| Quantity | Mean, 64 | SD, 32 | SD, 64 | First-order SD | Largest contribution |
|---|---:|---:|---:|---:|---|
| Wavelength (nm) | 990.1341 | 0.4588 | 0.4552 | 0.4530 | Etch depth |
| Threshold power loss (cm⁻¹) | 160.5245 | 8.4296 | 8.3446 | 8.4182 | Triangle side |
| Power loss margin (cm⁻¹) | 12.8451 | 3.1822 | 3.1487 | 3.1652 | Triangle side |

- No device changed its lasing mode or had an uncertain match. 64 devices cannot rule out rare changes.
- Doubling the sample changes each standard deviation by at most 1.1%.
- The first-order SD is √(Σ sᵢ²/3), with the slope sᵢ of each input per half-range.
