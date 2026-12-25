# Field inside one cell

`solve_cell_field` against Meep 1.36.0, for a slab in air with ε = 12 and thickness 0.5a. It has equilateral triangular holes of index 2 and side 0.5a. One height is inside the slab, 0.1a below its top. The other is 0.1a above the top.

One Meep run excites all four modes. A fit of decaying waves to the ringdown separates them. Each comparison covers Ex, Ey and Hz on a 12 × 12 grid at both heights together, after matching one complex factor per mode. The numbers are relative root-mean-square differences at a cutoff of 10.

| Mode | Four guided waves | + radiation | + higher orders | Both | Frequency, Caladan / Meep | Q, Caladan / Meep |
|---|---|---|---|---|---|---|
| A | 12.7% | 12.7% | 1.5% | 1.5% | 0.3481 / 0.3481 | 51500 / 54000 |
| B | 9.8% | 9.8% | 1.5% | 1.5% | 0.3509 / 0.3506 | > 10⁷ / > 10⁷ |
| C | 25.5% | 24.9% | 6.5% | 3.6% | 0.3646 / 0.3642 | 446 / 451 |
| D | 25.2% | 24.6% | 6.6% | 3.8% | 0.3655 / 0.3651 | 434 / 435 |

Between resolutions of 30 and 40 per period, the Meep fields change by 0.7% to 1.2% ([refinement.csv](refinement.csv)). Between cutoffs of 5, 10 and 20, the difference changes by up to 1.1 points, and not steadily, because the field jumps at the hole edges ([results.csv](results.csv)). The remaining 4% of the bright modes is larger than both. Its cause is not known.

```sh
python -m benchmarks.cell_field.run        # Caladan, 20 s
python -m benchmarks.cell_field.simulate   # Meep, 4 minutes on three cores
```
