# Fan and Joannopoulos (2002): slab resonances

The four lowest Γ-point resonances of a high-contrast slab in air (ε = 12, thickness 0.5a) as its holes grow, against Fig. 4 of [Phys. Rev. B 65, 235112](https://web.stanford.edu/group/fan/publication/Fan_PRB_65_235112_2002.pdf) and an independent Meep FDTD calculation.

![Figure readings, Meep and Caladan](figure.svg)

```sh
python -m benchmarks.fan_2002.run --output out
```

Add `--meep` to rerun the FDTD, which needs Meep.

- Both solvers give the figure's ordering of two singlets and a doublet.
- **Neither gives its absolute frequencies.** The figure is 1–2% high, even against the exact uniform slab. The paper's resolution is a likely cause but has not been tested.
- Caladan stays within 0.0006 of Meep in ωa/(2πc) up to r/a = 0.15. At 0.2 the doublet is 0.0022 high.
- Caladan's radiative Q agrees within 1% at r/a = 0.05 and 0.1. **It is 8% too low at 0.15 and 21% at 0.2** (162 against 206). A likely cause is the other guided modes of the slab, which are left out.
- With `repeated=False`, Q would be up to 2.6 times too high for small holes.

[results.csv](results.csv) holds both solvers at three refinements each. [digitized.csv](digitized.csv) holds the figure readings, good to ±0.0017.
