# Fabrication spread across devices

Run from the repository root with Caladan installed.

```sh
OPENBLAS_NUM_THREADS=1 python -m examples.fabrication.tolerances
```

Start from the [Liang 2012 ET stack](../../benchmarks/liang_2012/device.py)
with a 70 µm square cavity. Use the default extrapolated coupling with
reflections and 28 sections per side. This is a fabrication study using
the paper's geometry. Its process limits are illustrative.

One device has the same deviations in every cell. The inputs are independent
uniform deviations in triangle side (±3 nm), etch depth (±4 nm) and active
layer thickness (±2 nm). Deeper etching replaces GaAs below the patterned
film, leaving its upper interface fixed. Hole-to-hole disorder is outside
this model.

A scrambled Sobol sequence with seed 2012 gives 64 devices. The first 32
form a nested check. For each device, compare the two resolved lowest-loss
modes with the nominal pair by field overlap. Count the nominal lasing mode
moving to rank one as a change. Count missing and ambiguous matches separately.

## Recorded run

On commit 22af00a with Python 3.14.4 and SciPy 1.18.1, four workers took
56.8 seconds including the nominal device and six sensitivity solves while
another sweep shared the machine. Neither sample had a mode change or an
uncertain match. This sample cannot rule out rare changes.

| Quantity | Mean, 64 | SD, 32 | SD, 64 | First-order SD | Largest contribution |
|---|---:|---:|---:|---:|---|
| Wavelength (nm) | 993.7845 | 0.3794 | 0.3762 | 0.3746 | Etch depth |
| Threshold power loss (cm⁻¹) | 125.6071 | 4.5672 | 4.5238 | 4.5719 | Triangle side |
| Power loss margin (cm⁻¹) | 20.0900 | 1.9321 | 1.9086 | 1.9099 | Triangle side |

Each standard deviation changed by less than 1.3% on doubling the sample.
For the first-order comparison, express each input in units of its half-range.
Use central differences at ±0.1 in each coordinate to estimate the local
slopes. An independent uniform coordinate on [−1, 1] has variance 1/3, so
the predicted variance is the sum of the three squared slopes divided by
three. The largest squared slope identifies the dominant input for these
particular process limits. The comparison assumes a stable mode ordering.
