# Caladan

[![PyPI](https://img.shields.io/pypi/v/caladan)](https://pypi.org/project/caladan/) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25548283.svg)](https://doi.org/10.5281/zenodo.25548283)

Caladan is a Python library for modeling photonic crystal surface-emitting lasers (PCSELs) with coupled-wave theory. It takes a layered structure with a periodic hole pattern and predicts its lasing modes, threshold losses and beam.

![Far fields of cavities with circular and triangular holes](docs/images/far_field.png)

*Computed far fields of two 70 µm cavities that differ only in hole shape. Circular holes give a ring with a dark center. Triangular holes break the symmetry and give a single lobe. Made with [`examples/far_field.py`](examples/far_field.py).*

## What it computes

- Fourier coefficients of relative permittivity for circular, elliptical, triangular and polygonal holes on any 2D lattice
- The guided TE mode that lases and its overlap with each layer
- Direct, radiative and higher-order four-wave coupling on a square lattice
- The field inside a unit cell, from the four waves and the light they scatter
- Modes and threshold losses of infinite, square and rectangular cavities
- Far fields through either surface with refraction, polarization, divergence and beam quality
- Threshold gain, output power and linewidth
- Carrier diffusion, spatial hole burning and the current where a second mode lases
- GDSII layouts of finite cavities

Time-dependent lasing is planned.

## Install

Caladan needs Python 3.10–3.14. It depends on NumPy and SciPy. Install it in a [virtual environment](https://docs.python.org/3/library/venv.html):

```sh
python -m pip install caladan
```

The examples and benchmarks are in the repository. To run them or use the latest changes, install from a checkout:

```sh
git clone https://github.com/oakb1ack/caladan.git
cd caladan
python -m pip install .
```

Caladan is in beta. Before 1.0, solver arguments, result fields and numerical defaults may change. Record `caladan.__version__` and the Git commit for an unreleased checkout. See the [changelog](CHANGELOG.md) for changes.

## Example

Find the lasing mode of a 70 µm cavity with triangular air holes and its threshold power loss.

```python
import caladan as cal

a = 295e-9
gaas = cal.Material("GaAs", 3.52)
algaas = cal.Material("AlGaAs", 3.31)
hole = cal.EquilateralTriangle(0.6 * a, cal.Material("air", 1))
structure = cal.Structure(
    cal.Lattice.square(a),
    [cal.Layer(gaas, 120e-9), cal.Layer(gaas, 120e-9, pattern=hole)],
    lower=algaas,
    upper=algaas,
)

result = cal.solve_lasing(cal.solve_coupling(structure), length=70e-6)
print(f"threshold power loss {result.modes[0].power_loss / 100:.1f} /cm")
```

Check a structure by eye with [`examples/draw_structure.py`](examples/draw_structure.py):

![Layer stack and unit cell of the Liang 2012 device](docs/images/structure.png)

The [fabrication example](examples/fabrication) measures the spread in wavelength, threshold power loss and mode margin across nominally identical devices.

More scripts are in [`examples/`](examples). Each function's docstring gives its inputs, units and assumptions.

### Choose a cavity

[`examples/design.py`](examples/design.py) sweeps the area fraction of triangular inclusions (index 3.0) and the side of a square cavity. It chooses the largest power loss margin to the next mode with threshold power loss ≤ 50 cm⁻¹ and both beam widths at half maximum ≤ 0.65°. These limits are examples.

```sh
python examples/design.py
python examples/design.py --full --plot design.png
```

The short run compares four designs. The full run compares 16 and checks quadrature, Fourier cutoff and grid convergence at the selected point. It took about a minute on Linux with Python 3.14 and `OPENBLAS_NUM_THREADS=1`. Omit `--plot design.png` to run without matplotlib.

The circled design has 20% fill and a 150 µm side. Dashed lines mark the limits. The indices are fixed and the model omits heating and fabrication errors. [Errors in the surface loss](benchmarks/rcwa/README.md#validity-range) can change the mode ranking, so verify the shortlist with a full-wave solver.

![Wavelength, power loss, mode margin and beam width versus cavity size for four filling fractions](docs/images/design.png)

The [constrained search](examples/optimization) compares a grid with three local optimizations and checks whether the improvement survives numerical refinement and fabrication offsets.

## Conventions

- Lengths are in metres. Layers run bottom to top.
- Fields vary as exp(−iωt), so a positive imaginary index means loss.
- Coupled waves are ordered Rx, Sx, Ry, Sy.
- Finite-cavity eigenvalues are (δ − iα)L, where α is an amplitude loss. Gain is normally quoted for power, so compare it with `mode.power_loss`, which is 2α.
- `solve_finite` also finds modes that vary too fast for the model, and they can have the lowest loss. `mode.resolved` tells them apart, and `solve_lasing` leaves them out.
- `epsilon_fourier(layer, m, n)` averages ε(r) exp(−iG·r) over a cell. Liang's papers use the opposite sign. `liang_indices` converts between them.
- `structure.diffraction_orders(wavelength, (kx, ky))` lists open and grazing orders in each exterior. Wavevectors are in rad/m. If a nonzero order propagates, check the loss budget with a full-wave solver. The four-wave radiation calculation includes only the zeroth outgoing order.
- `solve_bands(coupling, reference, path)` gives frequency and loss of the four bands along a path of wavevectors near Γ. It agrees with [RCWA](benchmarks/rcwa/README.md#bands-near-γ) up to about 0.01 · 2π/a.
- `coupling_coefficients` gives κ1D, κ2D±, R, I and μ in the convention of [Inoue et al.](https://doi.org/10.1038/s41467-022-30910-7), where fields vary as exp(+iωt). It needs holes that are symmetric about y = x.
- For dispersive materials, define a function `device(wavelength)` that builds the same geometry with indices at that vacuum wavelength. Use `stack, ref = cal.solve_dispersive_bragg(device, (950e-9, 1050e-9))` with bounds inside your data. Pass `cal.solve_coupling(stack, mode=ref.order)` and `ref` to `solve_periodic` so the frequency shift includes material dispersion.
- `save_results` writes results with their structure and settings to an NPZ file that any NumPy can open. `load_results` restores them exactly.
- `solve_sensitivities(device, x, modes, step=dx)` gives the change of frequency, wavelength and power loss of each mode with a design parameter x, for any function `device(x)` that builds the structure.
- Results can be pickled. Those that hold arrays compare by identity. Compare their arrays with NumPy.

## Wavelength-dependent indices

For measured data, [examples/tabulated_index.py](examples/tabulated_index.py) uses a synthetic table of vacuum wavelength, refractive index and extinction. Supply the input unit and query in metres. Use the intersection of all tables’ ranges for the Bragg search. The TE profile uses the real part of the averaged permittivity. The Bragg reference reports absorption to first order. The example checks absorption separately with `solve_stack`, which retains the complex index.

[`examples/algaas.py`](examples/algaas.py) finds the Bragg wavelength of a patterned GaAs film between AlGaAs claddings and computes its band edges. It uses `cal.algaas_index(x, wavelength)`, the real index at 23 °C from [Gehrsitz et al.](https://doi.org/10.1063/1.373462). The Al mole fraction runs from 0 (GaAs) to 1 (AlAs). Supply vacuum wavelengths in metres, from 730 nm to below 3 µm, with photon energy at least 30 meV below the direct gap. The model omits absorption and strain. See the [sample comparisons](benchmarks/gehrsitz_2000).

## Validation

Each [benchmark](benchmarks) keeps its script, recorded data and write-up together, including what it does not reproduce.

| Reference | Compared | Result |
|---|---|---|
| [Liang 2011](benchmarks/liang_2011) | Band-edge frequency and radiation loss | All 18 fill-factor points agree within reading error. Frequencies are about 0.0001 high, probably because the paper fixes the wavelength of its effective index. |
| [Liang 2012](benchmarks/liang_2012) | Finite-cavity thresholds and beams | Modes A and B agree within 0.01 on the paper's grid, and both beam shapes match. Modes C and D do not, because the paper labels other modes for triangular holes and leaves out reflections. |
| [Wenzel 2025](benchmarks/wenzel_2025) | Coupling matrices, threshold gain and current | Every matrix entry of two devices agrees within 2% of the largest one. Threshold gain agrees within 2% and current within 3%. |
| [cwt3d](benchmarks/cwt3d) | Coupling matrices and cavity modes of an independent coupled-wave solver | All numbers agree within 10⁻⁶ for circles and right triangles. The page lists how the two projects differ. |
| [Zhang 2026](benchmarks/size_scaling) | Loss against cavity size | Edge and surface losses follow the paper's L⁻³ and L⁻² laws, with the prefactors that the band curvature predicts. |
| [Yoshida 2023](benchmarks/yoshida_2023) | Coupling design of the 3 mm, 50 W PCSEL | A double lattice reaches the published coefficients. Loss agrees with the paper's formula within 10%. The margin is 40 to 60% lower, because the formula holds along one diagonal only. |
| [Fan 2002](benchmarks/fan_2002) | High-contrast slab, against Meep FDTD | Frequencies are within 0.0006 up to r/a = 0.15. Radiative Q is within 1% up to r/a = 0.1, and 8% and 21% too low at 0.15 and 0.2. |
| [Cell field](benchmarks/cell_field) | Field of the four band-edge modes inside one cell, against Meep FDTD | The field agrees within 1.5% for the dark modes and 4% for the bright ones. The four waves alone are 10% to 25% off. |
| [Meep in 2D](benchmarks/meep_2d) | Edge loss of finite crystals without surface loss | The edge loss of mode A is within 4% and its envelope matches. That of C and D is up to 19% too low at the stronger contrast. |
| [RCWA](benchmarks/rcwa) | PCSEL loss against the distance to its surface | Reflections change Q by about three times in both. Caladan's Q is between 4% too high and 1.5 times too low. |
| [Liu 2012](benchmarks/liu_2012) | Transmission of the same slab in S4 | S4's closed form matches the paper's peaks. The paper's own settings miss the first. |
| [Cerjan 2019](benchmarks/cerjan_2019) | Radiative Q of a slab between columns, in Meep only | The high-Q ridge and channel boundary match. The isolated state at (0, 0.2) does not appear. |

Caladan is suited to low-contrast semiconductor PCSELs. Against RCWA for a typical laser, band-edge frequencies agree within 0.2%. The loss of strongly radiating modes is up to 30% too high for air holes, 9% at a hole index of 2 and 5% at 2.5 to 3. That of the most weakly radiating mode agrees within 7% from an index of 2. **Guided TM modes are left out,** which can matter when one lies close to the laser mode, so check a final design with a full-wave solver. See the [validity range](benchmarks/rcwa/README.md#validity-range).

## Citation

Cite Ali Muhsin Alfridawi, *Caladan: Coupled-wave modeling of photonic crystal surface-emitting lasers*, with the version or commit you used. The DOI [10.5281/zenodo.25548283](https://doi.org/10.5281/zenodo.25548283) covers all versions, and its page lists one for each release. GitHub can export BibTeX from [CITATION.cff](CITATION.cff).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and review expectations.

## License

[MIT](LICENSE)
