# PCSEL radiation and frequency against RCWA

The radiative Q of a PCSEL as its surface moves, from Caladan and from rigorous coupled-wave analysis (RCWA) with [grcwa](https://github.com/weiliangjinca/grcwa). The device is the circular-hole stack of Liang 2012 with an air surface above its upper cladding. The mode is the bright pair at Γ, usually labelled C and D.

```sh
pip install autograd && pip install --no-deps grcwa
python -m benchmarks.rcwa.surface > benchmarks/rcwa/surface.csv
```

| Cladding (nm) | RCWA | Caladan | Caladan without reflections |
|---:|---:|---:|---:|
| infinite | 523 | 456 | 369 |
| 1400 | 336 | 313 | 369 |
| 1420 | 369 | 306 | 369 |
| 1440 | 528 | 379 | 369 |
| 1460 | 892 | 593 | 369 |
| 1480 | 1152 | 936 | 369 |
| 1500 | 791 | 821 | 369 |
| 1520 | 478 | 498 | 369 |
| 1540 | 353 | 345 | 369 |
| 1560 | 342 | 300 | 369 |

- Light reflected by the surface changes Q by a factor of 3.4 in RCWA and 3.1 in Caladan. Relative to an infinite cladding, both range from about 0.65 to 2.1.
- **Caladan's Q is too low at most thicknesses,** by 1.1 times without the surface and at most 1.5 times with it. Its curve is slightly shifted. The columns without reflections leave out repeated scattering too.
- Frequencies agree within 0.0001 in ωa/2πc.
- From 49 to 101 Fourier orders, Q changes by at most 1.5% and the frequency by 0.00005. The pole fit leaves an error below 0.5% of the transmission.
- As a check, the same script gives Q = 209 for the Fan slab at r/a = 0.2, where Meep gives 206.
- Q = ω n_g / (2αc) throughout, with the power loss 2α from radiation alone and the group index n_g ([quality.py](../quality.py)). Before, this table used 2π/a over the power loss, which is 3% lower.

## Validity range

All four Γ-point modes of the Liang 2011 stack at a filling fraction of 0.16, as the index of the holes rises from air toward that of the host, 3.57. The holes are circles (CC) and equilateral triangles (ET).

```sh
python -m benchmarks.rcwa.band_edges > benchmarks/rcwa/band_edges.csv
python -m benchmarks.rcwa.polarization > benchmarks/rcwa/polarization.csv
```

| Q, Caladan / RCWA, at a hole index of | 1 | 2 | 2.5 | 3 | 3.3 |
|---|---:|---:|---:|---:|---:|
| CC C, D | 188 / 232 | 284 / 310 | 475 / 497 | 1350 / 1380 | 5420 / 6640 |
| ET A | 1840 / 2650 | 4390 / 5940 | 8880 / 10,800 | 26,900 / 29,500 | 96,600 / 100,000 |
| ET B | 394,000 / 736,000 | 33,800 / 31,700 | 31,700 / 29,900 | 82,600 / 83,600 | 572,000 / 604,000 |
| ET C | 183 / 225 | 297 / 323 | 512 / 535 | 1490 / 1550 | 5990 / 6200 |
| ET D | 194 / 253 | 313 / 340 | 545 / 565 | 1600 / 1620 | 6450 / 7100 |

- **Frequencies agree within 0.0005** in ωa/2πc for every mode, and within 0.0003 from an index of 2.
- **Bright modes:** Caladan's loss is 23 to 30% too high for air holes, 9% at an index of 2 and at most 5% at 2.5 and 3. At 3.3 it is 3 to 23% too high.
- **Weak modes:** the loss of ET mode B agrees within 7% from an index of 2. It is the small rest of contributions that nearly cancel, so light that scatters repeatedly decides it. With `repeated=False` it is about ninety times too low at an index of 2 and 24 times too high for air holes.
- **RCWA has not converged for ET mode A, nor for mode B with air holes.** Its Q for mode A still falls with the number of orders. If the error falls as one over their radius, it ends at 2070, 4650, 9160, 27,400 and 97,800, which Caladan matches within 11% for air holes and 6% otherwise. For mode B with air holes no limit can be given, but the Q of both exceeds 300,000.
- Circles keep A and B dark in both. RCWA gives Q above 10⁹, which is infinite to rounding.
- **Guided TM modes are left out,** which is a likely cause of the remaining errors, most of all at 3.3. [polarization.csv](polarization.csv) lists them between the TE band edges, some within 0.0003 of a mode that disagrees.
- Plain cutoffs of 5, 10 and 20 are in [band_edges.csv](band_edges.csv). From 10 to 20 they change the bright Q by at most 1.3%, that of ET mode A by up to 13% and that of ET mode B by up to 21%, both for air holes.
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
- **At high contrast the model has other errors, which the group index does not remove.** For air holes in the slab, the shift of the bright pair is 28% too large. RCWA itself still changes by 10% from 49 to 101 orders there.
