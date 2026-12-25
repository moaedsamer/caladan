# Why weak radiation changes with repeated scattering

Run `OPENBLAS_NUM_THREADS=1 python -m benchmarks.rcwa.scattering > benchmarks/rcwa/scattering.csv` from the repository root. The [table](scattering.csv) covers all four modes of the [Liang triangular stack](README.md#validity-range). The guide and reflections stay fixed. Compare equal square cutoffs of 5 and 10 first, then the two default extrapolations, which use different cutoff sequences.

For each overlap-matched mode, evaluate radiative Q three ways. First scatter once. Next keep the single-scattering radiation operator but substitute the repeated-scattering eigenvector and frequency. Finally use the repeated-scattering radiation operator too. The middle column is a diagnostic hybrid. It separates changes in the four waves from changes in their radiation in this order of substitution.

| Hole index, mode B | Single | Changed mode | Repeated | Recorded RCWA |
|---|---:|---:|---:|---:|
| 1 | 30,528 | 3,079 | 393,807 | 735,900 |
| 2 | 2,921,253 | 38,321 | 33,830 | 31,740 |
| 2.5 | 395,087 | 2,120,071 | 31,689 | 29,870 |
| 3 | 237,018 | 302,690 | 82,600 | 83,560 |
| 3.3 | 889,366 | 1,100,030 | 571,676 | 603,900 |

At index 2, changing the mode accounts for most of the correction despite a squared overlap of 0.992. At 2.5 the same substitution makes the error worse until the radiation operator changes. Both effects persist at equal cutoff 10. Repeated scattering explains the large change without introducing an additional guided TM branch. This does not rule out TM interactions in other stacks.

## Limits on predictions

- The references here are the 197-order requests in [band_edges.csv](band_edges.csv), or 397 for air. For mode B at indices 2 through 3.3, the default inverse Q differs by less than 7% from those references. The smallest predicted power loss in that subset is 38.3 m⁻¹ at 3.3. This is a tested point, not a universal detection limit.
- With air, repeated Q changes from 444,000 to 692,000 between cutoffs 5 and 10 and extrapolates to 394,000. The RCWA reference also moves substantially with truncation. Exclude that point and unresolved mode A cases from precision claims.
- Bright modes can get worse. For D at index 2, single and repeated Q are 321 and 313 against 340. At index 2.5, C moves from 527 to 512 against 535. See the [frequency dependence study](README.md#excess-loss-of-bright-modes). This comparison changes no production settings.
