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

See the [controlled scattering comparison](scattering.md) for the contributions of the mode and radiation operator to weak loss.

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
- **Guided TM modes are left out.** They are not the cause of the excess loss of bright modes, which the [next section](#excess-loss-of-bright-modes) explains. They were not tested at an index of 3.3. [polarization.csv](polarization.csv) lists them between the TE band edges, some within 0.0003 of a mode that disagrees.
- Plain cutoffs of 5, 10 and 20 are in [band_edges.csv](band_edges.csv). From 10 to 20 they change the bright Q by at most 1.3%, that of ET mode A by up to 13% and that of ET mode B by up to 21%, both for air holes.
- From 197 to 397 orders, RCWA changes the Q for air holes by at most 1% for bright modes, 12% for ET mode A and 35% for ET mode B, and frequencies by up to 0.00012. The sharp corners of ET converge slowest.

See the [extended weak-pole refinement](weak.md) for up to 613 requested orders, separate fit-window checks and remaining uncertainty. The table above retains the original reference settings.

## Bands near Γ

The four bands of the same stack as the in-plane wavevector q leaves Γ, along x and along the diagonal, for circles and triangles with a hole index of 2.5 and 3.

```sh
python -m benchmarks.rcwa.bands > benchmarks/rcwa/bands.csv   # about 50 minutes
```

| Largest difference from RCWA | Hole index 2.5 | Hole index 3 |
|---|---:|---:|
| Frequency ωa/2πc, q up to 0.01 · 2π/a | 0.0002 | 0.00007 |
| Loss, q up to 0.01 · 2π/a | 18% | 5% |
| Frequency, q up to 0.03 · 2π/a | 0.0003 | 0.00013 |
| Loss, q up to 0.03 · 2π/a | 2 times | 1.8 times |

- **The four-wave model holds up to about 0.01 · 2π/a,** which is an angle of 2° in air. Beyond 0.015 the loss of the two upper bands is up to two times too low.
- Losses below 4 × 10⁻⁵ in ωa/2πc are left out of the table. Up to 0.01 they are within 33%, or 8 × 10⁻⁶.
- Band C along x is nearly flat, and in 16 rows other light spoils the fit of its pole or that of a neighbor. Rows with a fit error above 0.01 are not compared.
- The table uses 101 RCWA orders. At the largest loss discrepancy near Γ (ET, index 2.5, along x, q = 0.002, band A), increasing the orders from 49 to 101 changes the power decay rate from 4.107 × 10⁻⁵ to 4.384 × 10⁻⁵. Caladan gives 5.178 × 10⁻⁵, so the difference falls from 26% to 18%.

## Excess loss of bright modes

Caladan solves the waves at the Bragg frequency. With air holes, bright modes lie 1% above it in the Liang stack and 5% above it in the slab at r/a = 0.2. There the light that scatters returns with another strength. [frequency.py](frequency.py) removes this approximation by solving at the frequency of each mode, and then adds the guided TM waves and other TE modes that the model leaves out.

```sh
python -m benchmarks.rcwa.frequency > benchmarks/rcwa/frequency.csv
```

| Q of the bright mode | At the Bragg frequency | At its own frequency | With other guided waves too | Reference, finest | Reference, limit |
|---|---:|---:|---:|---:|---:|
| CC C, index 1 | 188 | **232** | 233 | 231.7 | 231.5 |
| CC C, index 2 | 284 | **302** | 303 | 309.7 | 302 |
| CC C, index 2.5 | 475 | **483** | 484 | 497 | 484 |
| CC C, index 3 | 1352 | **1349** | – | 1382 | 1357 |
| ET C, index 1 | 183 | **222** | 223 | 225 | 221 |
| ET D, index 1 | 194 | **267** | 267 | 253 | 259 |
| ET C, index 2 | 297 | **312** | 313 | 323 | 313 |
| ET D, index 2 | 313 | **333** | 332 | 340 | 330 |
| Fan slab, r/a = 0.1 | 1667 | **1668** | 1669 | 1710 | – |
| Fan slab, r/a = 0.15 | 427 | **468** | 469 | 469 | – |
| Fan slab, r/a = 0.2 | 161 | **205** | 206 | 206 | – |

The reference is RCWA for CC and ET, and Meep for the [Fan slab](../fan_2002). The limit extrapolates the two finest RCWA runs in one over the radius of the orders, which is an assumption.

- **The fixed frequency causes the excess loss.** Without it, every Q in the table is within 3% of the limit, or of Meep. Frequencies of CC and ET agree with the limit within 0.0001.
- **For air holes, a little less than half of the change comes from the strength itself.** The rest comes from its slope with frequency, which changes the group index (row `own_matrix`).
- **The low-contrast limit is kept.** From an index of 3, the change in Q is below 1.5% for every mode.
- **Other guided waves change the bright Q by at most 2.2%** if every mode is solved at its own frequency. At the Bragg frequency, adding them makes Q worse for air holes. Empty cells mark a guided TM mode too close to separate.
- **Expanding the matrix to first order in frequency recovers only half** of the change for CC with air holes (210), and less for the slab (175 at r/a = 0.2). A correction in the solver needs each mode at its own frequency.
- **Weak modes** change by at most 9%. For ET mode A with air holes, Q goes from 1840 to 1940. The finest RCWA run gives 2650 and its limit is 1810.
- Doubling all cutoffs changes Q by 0.1% for CC and 3% for the slab at r/a = 0.1. The smallest hole, r/a = 0.05, needs the larger ones.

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
