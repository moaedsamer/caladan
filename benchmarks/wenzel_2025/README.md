# Wenzel et al. (2025): guided mode and coupling matrices

Caladan against [IEEE JQE 61(1), 2025](https://arxiv.org/pdf/2402.11246), which prints a full layer table and the 4 × 4 coupling matrices of two devices, with triangular air holes and InGaP features in GaAs. `layers.csv` holds Table I and `matrices.csv` Table IV.

```sh
python -m benchmarks.wenzel_2025.run
```

| | Air, paper | Air, Caladan | InGaP, paper | InGaP, Caladan |
|---|---:|---:|---:|---:|
| Effective index | 3.328 | 3.3281 | 3.374 | 3.3739 |
| Active confinement | 0.014 | 0.0139 | 0.0099 | 0.0099 |
| Waveguide absorption (/cm) | 0.75 | 0.748 | 1.85 | 1.855 |
| Rx from Rx (/cm) | 776 − 206i | 761.4 − 206.1i | 50 − 14i | 49.1 − 14.4i |
| Rx from Sx (/cm) | −604 − 768i | −604.2 − 757.3i | −330 + 147i | −329.6 + 148.5i |
| Sx from Rx (/cm) | −197 + 704i | −197.0 + 693.4i | −306 − 133i | −304.9 − 133.5i |
| Rx from Ry (/cm) | 245 | 244.6 | 10 | 10.3 |
| Rx from Sy (/cm) | 286 + 47i | 287.6 + 46.2i | 27 + 9i | 26.9 + 9.3i |

- **Agreement:** no entry differs by more than 18 /cm (air) or 1.9 /cm (InGaP), which is 1.8% and 0.5% of the largest entry. All imaginary diagonals and the coupling between x and y waves agree within 2 /cm. Within the paper's rounding are the Rx–Ry type entries for air, and all coupling between x and y waves for InGaP.
- **Error in the paper:** both holes are symmetric under exchange of x and y, so the Rx and Ry blocks should be equal. The printed ones differ by up to 7 /cm for air. That is up to half of the difference to Caladan. The rest is unexplained.
- **Cutoff:** the paper states a cutoff of m² + n² ≤ 200. With a square cutoff of 14, which includes more orders, Caladan's diagonal is still 9% too low. The default sum, extrapolated to infinity, comes within 2%.
- **Reflections:** without them, the imaginary diagonal would be 178 instead of 206 /cm for air.

The paper uses exp(+iωt), so its matrices are conjugated here. The directions of the waves and of the hole stay the same. The origin is read from its Fig. 1b, where the square around the triangle is centered in the cell. Nothing was fitted.

Layers 1 and 18 have a higher index than the mode and are replaced by the cladding next to them (#75).
