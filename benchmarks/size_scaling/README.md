# Zhang et al. (2026): losses of large cavities

How edge and surface loss fall with cavity size, against [arXiv:2603.02880](https://arxiv.org/abs/2603.02880). The cavities use the Table 1 stack with circular or right isosceles triangular holes at a filling fraction of 0.16, and are 1000 to 16000 periods wide.

```sh
python -m benchmarks.size_scaling.scaling > benchmarks/size_scaling/losses.csv
python -m benchmarks.size_scaling.scaling curvature > benchmarks/size_scaling/curvature.csv
```

The paper finds that edge loss falls as L⁻³, and surface loss above its infinite-lattice value as L⁻². Exponents between neighbouring sizes, on 80 sections:

| Hole | Mode | Edge | Surface |
|---|---|---:|---:|
| Circle | A | −2.992 to −2.999 | −1.990 to −1.999 |
| Circle | B | −2.976 to −2.998 | −1.969 to −1.997 |
| Triangle | A | −2.986 to −2.999 | −1.982 to −1.999 |
| Triangle | B | −2.978 to −2.998 | −1.971 to −1.997 |

Eqs. 14 and 16 tie the prefactors to the band curvature but leave the constants open. In a large cavity the envelope is sin(πx/L) sin(πy/L), which fixes them. With d″ the second derivative of δ − iα at Γ and α an amplitude loss:

- surface loss − its infinite value = −2π² Im d″ / L²
- edge loss = 8π² |d″|² / L³

At 16000 periods the solver gives 0.9981 to 0.9996 of the predicted surface loss and 0.9991 to 1.0002 of the edge loss.

- From 56 to 80 sections, edge losses change by up to 0.07% and surface losses by 0.03%. The exponents change by less than 0.0001.
- The edge formula assumes that all four waves are equally strong at Γ. That is exact for the circle. For the triangle they carry 21% to 29% of the power each in mode A, and the formula still holds within 0.1%.
- The paper's model scatters once, so the script passes `repeated=False`.
- The paper gives its losses only in plots, so they are not compared one by one.
- The paper's double-lattice cell is left out.
