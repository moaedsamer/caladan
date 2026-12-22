# Benchmarks

Each directory compares Caladan with published results. It holds the scripts, recorded data and a write-up of the method, errors and limitations.

| Directory | Reference | External solver |
|---|---|---|
| [liang_2011](liang_2011) | Infinite periodic PCSELs | None |
| [liang_2012](liang_2012) | Finite square cavities and beams | None |
| [wenzel_2025](wenzel_2025) | Coupling matrices, thresholds, linewidth and single-mode limit of two devices | None |
| [size_scaling](size_scaling) | Losses of cavities up to 16000 periods wide | None |
| [rcwa](rcwa) | Radiation of a PCSEL with an air surface | grcwa |
| [fan_2002](fan_2002) | Guided resonances of a slab in air | Meep |
| [liu_2012](liu_2012) | Transmission of the same slab | S4 |
| [cerjan_2019](cerjan_2019) | Bound states of a slab between columns | Meep |

Run them as modules from the repository root after installing Caladan.

```sh
python -m benchmarks.fan_2002.run --output out
```

Meep, S4, grcwa and matplotlib are optional. Without them, the scripts reuse the recorded results and skip the plots.
