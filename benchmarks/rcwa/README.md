# PCSEL radiation and frequency against RCWA

The radiative Q of a PCSEL as its surface moves, from Caladan and from rigorous coupled-wave analysis (RCWA) with [grcwa](https://github.com/weiliangjinca/grcwa). The device is the circular-hole stack of Liang 2012 with an air surface above its upper cladding. The mode is the bright pair at Γ, usually labelled C and D.

```sh
pip install autograd && pip install --no-deps grcwa
python -m benchmarks.rcwa.surface > benchmarks/rcwa/surface.csv
```

| Cladding (nm) | RCWA | Caladan | Caladan without reflections |
|---:|---:|---:|---:|
| infinite | 523 | 368 | 359 |
| 1400 | 337 | 265 | 359 |
| 1420 | 369 | 244 | 359 |
| 1440 | 528 | 285 | 359 |
| 1460 | 892 | 432 | 359 |
| 1480 | 1152 | 716 | 359 |
| 1500 | 791 | 696 | 359 |
| 1520 | 478 | 436 | 359 |
| 1540 | 353 | 298 | 359 |
| 1560 | 342 | 247 | 359 |

- Light reflected by the surface changes Q by a factor of 3.4 in RCWA and 2.9 in Caladan. Relative to an infinite cladding, both range from about 0.65 to 2.
- **Caladan's Q is too low at every thickness,** by 1.4 times without the surface. Its curve is also shifted by about 15 nm. This remains without reflections, so it comes from the four-wave model and not from the layers. A likely part of it is light that scatters through higher orders before it leaves, which the model leaves out.
- Frequencies agree within 0.0004 in ωa/2πc.
- From 49 to 101 Fourier orders, Q changes by at most 1.5% and the frequency by 0.00005. The pole fit leaves an error below 0.5% of the transmission.
- As a check, the same script gives Q = 209 for the Fan slab at r/a = 0.2, where Meep gives 206.
- Caladan's Q is 2π/a over the power loss. The group index would raise it by 2%.

## Group index

Caladan converts detuning into frequency with the group index n_g. [contrast.csv](contrast.csv) tests this on the bright pair of the Liang 2011 stack and the [Fan slab](../fan_2002), as the index of square holes approaches that of the host.

```sh
python -m benchmarks.rcwa.contrast > benchmarks/rcwa/contrast.csv
```

| Device | RCWA shift over the shift with n_eff, at zero contrast | n_eff/n_g |
|---|---:|---:|
| Liang 2011 | 0.969 | 0.969 |
| Fan slab | 0.811 | 0.811 |

- The effective index would give 1. The RCWA values are the same for 25, 49 and 101 orders.
- **At high contrast the model has other errors, which the group index does not remove.** For air holes in the slab, the shift of the bright pair is a third too small, and the effective index would come closer by accident. RCWA itself still changes by 10% from 49 to 101 orders there.
