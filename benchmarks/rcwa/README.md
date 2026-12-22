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

## Validity range

All four Γ-point modes of the Liang 2011 stack at a filling fraction of 0.16, as the index of the holes rises from air toward that of the host, 3.57. The holes are circles (CC) and equilateral triangles (ET).

```sh
python -m benchmarks.rcwa.band_edges > benchmarks/rcwa/band_edges.csv
python -m benchmarks.rcwa.polarization > benchmarks/rcwa/polarization.csv
```

| Q, Caladan / RCWA, at a hole index of | 1 | 2 | 2.5 | 3 | 3.3 |
|---|---:|---:|---:|---:|---:|
| CC C, D | 168 / 232 | 276 / 310 | 476 / 497 | 1370 / 1380 | 5470 / 6640 |
| ET A | 3430 / 2650 | 6020 / 5940 | 11,000 / 11,000 | 30,000 / 30,000 | 110,000 / 100,000 |
| ET B | 31,000 / 740,000 | 2,900,000 / 32,000 | 400,000 / 30,000 | 240,000 / 84,000 | 890,000 / 600,000 |
| ET C | 186 / 225 | 305 / 323 | 527 / 535 | 1520 / 1550 | 6060 / 6200 |
| ET D | 197 / 253 | 321 / 340 | 554 / 565 | 1600 / 1620 | 6450 / 7100 |

- **Frequencies agree within 0.0008** in ωa/2πc for every mode, and within 0.0005 from an index of 2.
- **Bright modes:** Caladan's loss is 22 to 38% too high for air holes, 6 to 12% at an index of 2 and at most 5% at 2.5 and 3. At 3.3 it is 2 to 21% too high.
- **Do not trust the loss of a mode that radiates weakly.** For ET mode B, Caladan is about ninety times too low at an index of 2 and 24 times too high for air holes. RCWA has converged there from an index of 2, but not for air holes.
- Circles keep A and B dark in both. RCWA gives Q above 10⁹, which is infinite to rounding.
- A likely cause of the errors in ET mode B and at 3.3 is **TM modes, which Caladan leaves out.** [polarization.csv](polarization.csv) lists them between the TE band edges, some within 0.0003 of a mode that disagrees. Light that scatters twice before it leaves is also missing.
- Cutoffs of 5, 10 and 20 are in [band_edges.csv](band_edges.csv). They change the bright Q by at most 2%, that of ET mode A by up to 23% and that of ET mode B by up to a factor of nine.
- From 197 to 397 orders, RCWA changes the Q for air holes by at most 1% for bright modes, 12% for ET mode A and 35% for ET mode B, and frequencies by up to 0.00012. The sharp corners of ET converge slowest.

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
