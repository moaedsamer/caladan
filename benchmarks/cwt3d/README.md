# Comparison with cwt3d

Coupling matrices, band edges and 70 µm cavity modes against [cwt3d](https://github.com/maple367/3D-CWT) 1.4.0, an independent coupled-wave solver. The device is the Liang 2012 stack with circular (CC), equilateral (ET) and right isosceles (RIT) holes, 14 sections and a cutoff of 10.

```sh
pip install --no-deps cwt3d==1.4.0
export OPENBLAS_NUM_THREADS=1
python -m benchmarks.cwt3d.run > benchmarks/cwt3d/results.csv
```

Both codes run with the Green function of Liang's thesis, where the patterned film has no end (`film`, `reflections=False`), and with the one of the whole stack (`layered`, the default of both). cwt3d has only the second, so the script replaces it for the first. It scatters once, so Caladan runs with `repeated=False`.

- **For CC and RIT, all numbers agree within 10⁻⁶** in cm⁻¹ or in (δ − iα)L, with either Green function. The two codes solve the same equations and share no code.
- For ET, matrix entries agree within 1.5 cm⁻¹ of at most 587, and αL within 0.003. cwt3d has no equilateral triangle and samples it on a pixel grid. The largest difference falls from 2.4 to 1.5 to 0.5 cm⁻¹ with 1024, 2048 and 4096 pixels per side.
- The choice of Green function matters more. Reflections lower αL of the leaky modes C and D by about 0.04.

Both codes use the same model, so this checks the implementation and not the physics. See [rcwa](../rcwa) and [fan_2002](../fan_2002) for that.

## Differences

| | Caladan | cwt3d 1.4.0 |
|---|---|---|
| Fields | exp(−iωt), δ − iα, metres | exp(+iωt), δ + iα, micrometres |
| Exact hole shapes | Circle, ellipse, polygon | Circle, right triangle |
| Sampled hole images | No, trace them as polygons | Yes |
| Repeated scattering | By default | No |
| Orders beyond the cutoff | Extrapolated by default | Left out |
| Above threshold | Steady state | Dynamics in time |
| Beams | Far field and M² | Not included |

[results.csv](results.csv) holds both sets of numbers.
