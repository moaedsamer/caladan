# Fan and Joannopoulos (2002): slab resonances

The four lowest Γ-point resonances of a high-contrast slab in air (ε = 12, thickness 0.5a) as its holes grow, against Fig. 4 of [Phys. Rev. B 65, 235112](https://web.stanford.edu/group/fan/publication/Fan_PRB_65_235112_2002.pdf) and an independent Meep FDTD calculation.

![Figure readings, Meep and Caladan](figure.svg)

```sh
python -m benchmarks.fan_2002.run --output out
```

Add `--meep` to rerun the FDTD, which needs Meep.

- Both solvers give the figure's ordering of two singlets and a doublet.
- **Neither gives its absolute frequencies.** The figure is 1–2% high, even against the exact uniform slab. The paper's resolution is a likely cause but has not been tested.
- Caladan stays within 0.004 of Meep in ωa/(2πc) up to r/a = 0.15. At 0.2 the doublet is 0.0043 low. Evaluating the couplings at the frequency of the mode instead of the Bragg frequency changes this by only 0.0002, so it is an error of the four-wave model.
- **Caladan's radiative Q is off by up to a factor of two.** It is 2.1 times too high at r/a = 0.05, 1.6 times at 0.1 and 1.2 times at 0.15, and 12% too low at 0.2 (181 against 206). Without reflections at the slab faces it would be 1.6 to 3.4 times too low. A likely cause is that small holes concentrate the field, which the four-wave model leaves out.

[results.csv](results.csv) holds both solvers at three refinements each. [digitized.csv](digitized.csv) holds the figure readings, good to ±0.0017.
