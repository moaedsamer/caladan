# Benchmarks

Each directory compares Caladan with published results. It holds the scripts, recorded data and a write-up of the method, errors and limitations.

| Directory | Reference | External solver |
|---|---|---|
| [gehrsitz_2000](gehrsitz_2000) | AlGaAs index at 23 °C against individual sample fits | None |
| [liang_2011](liang_2011) | Infinite periodic PCSELs | None |
| [liang_2012](liang_2012) | Finite square cavities and beams | None |
| [wenzel_2025](wenzel_2025) | Coupling matrices, thresholds, linewidth and single-mode limit of two devices | None |
| [cwt3d](cwt3d) | The same model in an independent solver | cwt3d |
| [yoshida_2023](yoshida_2023) | Coupling coefficients, loss and margin of a 3 mm PCSEL | None |
| [size_scaling](size_scaling) | Losses of cavities up to 16000 periods wide | None |
| [rcwa](rcwa) | Radiation of a PCSEL with an air surface, and its validity range in hole index | grcwa |
| [fan_2002](fan_2002) | Guided resonances of a slab in air | Meep |
| [cell_field](cell_field) | Field inside one cell of a slab in air | Meep |
| [meep_2d](meep_2d) | Edge loss of finite 2D crystals | Meep |
| [liu_2012](liu_2012) | Transmission of the same slab | S4 |
| [cerjan_2019](cerjan_2019) | Bound states of a slab between columns | Meep |

See [solver cost](cost) for separate timing and peak memory measurements on Linux.

Rerun every benchmark that needs only Caladan, and compare it with the recorded data. This takes about six minutes. Give names to run only some.

```sh
python -m benchmarks
python -m benchmarks liang_2011 wenzel_2025/linewidth.csv
```

The table shows the case of each quantity that changed most. The exit code is 1 if a change exceeds its limit. The limits are in [`__main__.py`](__main__.py).

Each benchmark also runs as a module from the repository root after installing Caladan.

```sh
python -m benchmarks.fan_2002.run --output out
```

Meep, S4, grcwa, cwt3d and matplotlib are optional. Without them, the scripts reuse the recorded results and skip the plots.
