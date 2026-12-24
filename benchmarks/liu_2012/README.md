# Liu and Fan (2012): slab transmission

Transmission of the r/a = 0.2 [Fan slab](../fan_2002) in S4, against Figs. 7 and 8 of [Comput. Phys. Commun. 183, 2233](https://web.stanford.edu/group/fan/publication/Liu_ComputerPhysicsCommunications_183_2233_2012.pdf).

![S4 spectrum and Fig. 7 window](figure.svg)

```sh
python -m benchmarks.liu_2012.run --output out
```

Add `--s4` to rerun S4, which takes about an hour and needs [phoebe-p/S4](https://github.com/phoebe-p/S4) built from source (commit `9569f5e` was used). The `S4` package on PyPI is unrelated.

- S4's closed form reproduces the "Closed" markers of Fig. 8 within 0.00005 in a/λ.
- **The paper's own settings do not reproduce its figures.** With 100 requested orders, polarization decomposition puts peak 1 0.0053 high and peak 3 0.0007 high. The authors' original S4 misses peak 1 in the same way.
- For the lowest bright resonance, S4 gives Q = 205, Meep 206 and the paper about 213. Caladan gives 162, and a frequency 0.0017 too high.
- The recorded files were assembled from an interrupted run. `--s4` has not completed end to end in one process.
