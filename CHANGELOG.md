# Changelog

## Unreleased

### Changed

- **Losses and frequencies change:** `solve_coupling` now lets light scatter any number of times before it returns to the guided waves or leaves. With one scattering, the loss of weakly radiating modes could be wrong by a factor of ninety. It is now within 7% of RCWA for holes with an index of 2 or more. Pass `repeated=False` for the results of 0.1.0. `reflections=False` still means one scattering. ([#177](https://github.com/oakb1ack/caladan/issues/177))
- The default of `solve_coupling` extrapolates from cutoffs of 10, 5 and 2, and takes about a second for air holes.
- `check_convergence` checks cutoffs of 5, 10 and 20 by default.

### Added

- Run `python tools/check_release.py v0.1.0` with a candidate tag to check release metadata locally before tagging.
- Resume interrupted benchmark comparisons from completed records with `--checkpoint-dir`.
- Use `python tools/test.py --timeout 120` to limit each test file to 120 seconds. The default remains unlimited.
- Include refraction and angle-dependent reflection with `solve_far_field(mode, structure=structure)`, and choose the observation medium with `medium`. Light from an AlGaAs cladding loses 29% of its power at an air surface. ([#195](https://github.com/oakb1ack/caladan/issues/195))
- Use [tabulated optical constants](examples/tabulated_index.py) in a dispersive Bragg calculation with explicit wavelength units. ([#334](https://github.com/oakb1ack/caladan/issues/334))
- Compute Ex, Ey and Hz inside one cell with `solve_cell_field`, split into the four guided waves, the radiation and the higher orders. [`examples/cell_field.py`](examples/cell_field.py) plots the four band-edge modes. ([#102](https://github.com/oakb1ack/caladan/issues/102))
- Estimate device-to-device variation in threshold power loss, wavelength and mode margin with [`examples/fabrication/tolerances.py`](examples/fabrication/tolerances.py). ([#97](https://github.com/oakb1ack/caladan/issues/97))
- Follow the modes of finite cavities through a design sweep with `track_finite_modes`. It reports the loss rank, missing modes and ambiguous matches. `examples/track_modes.py` shows two modes that exchange their loss order. ([#202](https://github.com/oakb1ack/caladan/issues/202))
- Compute the far field through the lower surface with `solve_far_field(mode, surface="lower")`. The upper surface stays the default. `Coupling.lower_waves` holds the emitted amplitudes. ([#203](https://github.com/oakb1ack/caladan/issues/203))
- Read polarization maps and collect light over a cone with `FarField.stokes`. ([#198](https://github.com/oakb1ack/caladan/issues/198))
- Export the holes of a finite cavity to a GDSII file with `write_gds`. `Circle.outline` and `Ellipse.outline` take the number of points. ([#200](https://github.com/oakb1ack/caladan/issues/200))
- Identify propagating and grazing diffraction orders in each cladding with `Structure.diffraction_orders`. ([#255](https://github.com/oakb1ack/caladan/issues/255))
- Compute frequency and loss of the four bands near Γ with `solve_bands`, or at one wavevector with `solve_periodic(..., wavevector=(kx, ky))`. ([#61](https://github.com/oakb1ack/caladan/issues/61))
- Search triangular-hole designs under wavelength, surface loss and feature size constraints with [`examples/optimization/search.py`](examples/optimization/search.py). ([#98](https://github.com/oakb1ack/caladan/issues/98))
- Save couplings, modes and far fields with their structure, settings and version in one NPZ file with `save_results`, and read it with `load_results`. ([#68](https://github.com/oakb1ack/caladan/issues/68))
- Report κ1D, κ2D±, R, I, μ and θpc of recent PCSEL papers with `coupling_coefficients`. ([#90](https://github.com/oakb1ack/caladan/issues/90))
- Differentiate frequency, wavelength and power loss with any design parameter with `solve_sensitivities`, for periodic and finite modes. ([#96](https://github.com/oakb1ack/caladan/issues/96))
- Separate changes in mode shape from changes in radiation in the [repeated scattering study](benchmarks/rcwa/scattering.py). ([#177](https://github.com/oakb1ack/caladan/issues/177))
- `Coupling.repeated` holds what repeated scattering adds to the coupling matrix.
- Check how Fourier truncation and fit window affect [weak triangular-hole resonances](benchmarks/rcwa/weak.py). ([#192](https://github.com/oakb1ack/caladan/issues/192))
- `solve_coupling` warns when large holes leave the guide so close to cutoff that repeated scattering diverges.

### Fixed

- The import check reads dependency names from TOML even when requirements use extras, markers or single quotes.
- The reproducibility check now reports explicit `None` seeds passed to `default_rng`.
- The loss label check now recognizes inverse metres and centimetres written with superscripts or caret notation.
- A malformed Python file now gets a located syntax diagnostic without hiding errors in other files.
- The test runner prints completed files immediately and keeps the original order in the final rerun command.
- The Markdown checker validates local files and headings linked through reference definitions.
- A failed `save_results` write preserves the previous archive. Successful saves replace the destination file. ([#284](https://github.com/oakb1ack/caladan/issues/284))
- `tools/test.py` rejects a `--jobs` count below one with a usage error. ([#295](https://github.com/oakb1ack/caladan/issues/295))
- The Markdown link checker now accepts numbered links to repeated headings such as `#results-1`.
- `solve_lasing` no longer fails with "no counterpart on the coarse grid" for a mode that is resolved only on the finer grid.
- `write_gds` rejects rounding that joins separate hole outlines. Reduce the database unit to keep the gap open. ([#230](https://github.com/oakb1ack/caladan/issues/230))
- A structure, reference and coupling of different devices now raise `ValueError` in `solve_periodic`, `solve_threshold_gain`, `solve_light_current`, `solve_linewidth`, `solve_operating_point` and `solve_mode_limit`. Before, a wrong structure could change the threshold gain by a factor of two without a warning. Pass the structure that the reference was solved for.

## 0.1.0 - 2026-12-22

### Added

- Compare low-contrast cavity designs by wavelength, power loss, mode margin and beam width in `examples/design.py`.
- Reproduce the Cerjan et al. Fig. 1(c) radiative Q map with an optional Meep benchmark.
- License Caladan under MIT.
- Report the installed version in `caladan.__version__`, ship inline types and provide citation metadata.
- Compute polarization-resolved far fields and divergence of finite-cavity modes. `solve_coupling` also returns the emitted wave amplitudes.
- Reproduce Liu and Fan Figs. 7–8 transmission peaks with an optional S4 benchmark.
- Compare Γ-point resonance splitting with Fan and Joannopoulos Fig. 4 and Meep in a runnable benchmark.
- Compare finite thresholds, lateral escape and radiation across cavity sizes.
- Solve finite square cavities on a staggered grid with open edges.
- Reproduce Liang 2011 band-edge frequencies and radiation constants with a runnable CSV benchmark.
- Solve the infinite periodic four-wave spectrum from assembled or supplied coupling matrices.
- Include higher-order scattering in four-wave coupling with an adjustable square cutoff.
- Compute separate direct and radiative four-wave coupling matrices in inverse metres.
- Calculate complex Fourier coefficients for equilateral and right isosceles triangles and convert Liang harmonic indices.
- Compute the real refractive index of AlGaAs at 23 °C with `algaas_index`.
- Solve for the Bragg wavelength and group index with wavelength-dependent materials via `solve_dispersive_bragg`.
- Find the square-lattice Bragg frequency, effective index and layer overlaps of the fundamental TE mode.
- Solve for the fundamental bound TE propagation constant and normalized field at a fixed vacuum wavelength.
- Sample the averaged vertical permittivity profile with optional semi-infinite upper and lower claddings.
- Define periodic structures with named materials, a shared lattice and layers containing at most one circular inclusion per cell.
- Calculate reciprocal lattice vectors and complex Fourier coefficients of relative permittivity, including the phase from an off-center inclusion.
- `solve_stack` computes reflection, transmission and absorption of a layer stack at normal incidence. `solve_source` returns the field of a source plane inside it.
- `mode.field(z)` accepts arrays of heights.
- `solve_te_modes` returns every bound TE mode. `BraggReference.guided` lists their effective indices, and `solve_bragg` and `solve_coupling` warn when there is more than one.
- `Ellipse` and `Polygon` holes, with any rotation. `examples/traced_hole.py` turns the image of a rounded hole into a polygon.
- `PeriodicMode.parity` gives the symmetry of a mode, and `track_modes` follows each physical mode through a sweep when the labels A to D change places.
- `FiniteMode` splits its power loss into `edge_loss` and `surface_loss`, and gives the `surface_fraction`.
- `solve_lasing` finds the resolved modes with the lowest loss, the margin between them and the grid error, without a target.
- `FarField.radiant_intensity(power)` gives the beam in power per steradian and `FarField.power_fraction()` the share of the lost power it carries, so beams of different modes can be compared and added.
- `FarField.quality()` returns M² along x and y, `divergence(level)` measures widths at any level such as 1/e², and `power_fraction(half_angle)` gives the power within a cone.
- Layers and claddings accept weak absorption or gain, up to an averaged imaginary permittivity of 0.1. `BraggReference.absorption_loss` and `FiniteMode.absorption_loss` report it separately from edge and surface loss.
- `solve_threshold_gain` converts the loss of a cavity mode into the material gain that the active layers need. See `examples/threshold_gain.py`.
- `benchmarks/size_scaling` checks how edge and surface losses fall with cavity size against Zhang et al. (2026).
- A layer accepts a sequence of holes in each unit cell, such as a double lattice. `examples/double_lattice.py` shows how their separation weakens the feedback.
- `outline()` on every hole returns its boundary, and `examples/draw_structure.py` draws the layer stack, the guided mode and the unit cell.
- `Coupling.upward` and `Coupling.downward`, and `FiniteMode.upward_loss` and `FiniteMode.downward_loss`, separate the light that leaves through each surface.
- `benchmarks/rcwa` compares the radiation of a PCSEL near an air surface with RCWA.
- `solve_coupling` accepts several patterned layers, for stacked patterns and holes that change with depth.
- `solve_finite` and `solve_lasing` accept a complex `reflectivity` for the cavity edges, one for all or one per side.
- `solve_finite` and `solve_lasing` accept a pair of sides and of section counts for rectangular cavities. `FiniteMode` has `sides`, `scale` and `detuning`.
- `GainMedium` relates carrier density to gain, index change, free-carrier absorption and recombination. See `examples/carriers.py`.
- `benchmarks/wenzel_2025` compares the guided mode, both coupling matrices, threshold gain, current, efficiency and linewidth with Wenzel et al. (2025).
- `solve_light_current` gives output power against current for one mode with uniform carriers. See `examples/light_current.py`.
- `solve_linewidth` gives the intrinsic linewidth of a mode with its effective Henry factor, and `FiniteMode.petermann` the Petermann factor.
- `solve_finite` and `solve_lasing` accept maps of local `detuning` and `loss`, for electrodes smaller than the cavity and gradients. See `examples/electrode.py`.
- `solve_carriers` gives the carrier density for a map of the current, with diffusion, nonlinear recombination, stimulated emission and losses at the sides. `GainMedium.maps` turns it into the detuning and loss maps of `solve_lasing`.
- `check_convergence` varies quadrature order, cutoff and sections of a cavity one at a time and estimates the error that each leaves in wavelength, power loss and margin. Print the result for a table.
- `solve_operating_point` balances a lasing mode with the carriers that it depletes, and `solve_mode_limit` finds the current and power at which a second mode reaches threshold.
- `python -m benchmarks` reruns every benchmark that needs only Caladan and reports what changed against the recorded data.

### Changed

- `FarField.resolution` is a pair (x, y). For a square, use `resolution[0]`.
- Comparisons with published results now live in `benchmarks/`, one directory per paper. See `benchmarks/README.md` for how to run them.
- Caladan now uses Python, NumPy and SciPy. Contributors can install the project with `python -m pip install -e .` without building a Rust extension.
- `solve_far_field(mode, theta_x, theta_y)` takes the coupling from the mode, so a beam cannot mix two devices. Remove the first argument from existing calls. `FiniteMode` has a new `coupling` field.
- `solve_coupling` extrapolates higher orders to an infinite cutoff by default. Radiation losses of triangular holes change most: mode B of the Liang 2012 device rises from 1.69 to 2.90 /cm. Pass `cutoff=10` to get the previous results.
- `solve_coupling` includes the light that the other layers, surfaces and mirrors reflect. Far fields carry the power that leaves through the top. Pass `reflections=False` for the previous model, which Liang's papers use.
- Mode frequencies and the wavelength of `check_convergence` use the group index, as RCWA confirms for weak contrast. `BraggReference.group_index` reports it. Before, the distance of a mode from the Bragg frequency was 2 to 3% too large in a laser and about 23% in a slab in air.

### Fixed

- The higher orders of `solve_coupling` include the absorption or gain of the patterned layer in full. The loss of a dark mode was too low by about 6% of what an absorbing patterned layer takes.
- `order`, `cutoff`, `sections` and `count` accept NumPy integers.
- NumPy is declared as a direct dependency, with 1.21.2 as the oldest supported version.
- `FiniteMode` has `amplitude_loss` and `power_loss` in inverse metres. The README and `examples/far_field.py` now print the power loss, which is twice the amplitude loss they printed before.
- Every result can be pickled, so `multiprocessing` sweeps can return it. `Coupling`, `PeriodicMode`, `FiniteMode` and `FarField` compare by identity instead of raising.
- `solve_finite` keeps extra modes accurate when the target is an eigenvalue, and raises `RuntimeError` instead of returning a mode with a relative residual above 1e-9. Requests for several modes now find every member of a degenerate pair.
- `solve_coupling(reflections=False)` warns when a surface or mirror would reflect more than 2% of the radiation, which that model ignores.
- Repeated `solve_finite` calls return the same fields. The phase and the basis of degenerate modes follow a documented rule.
- `FiniteMode.resolved` tells whether the grid and the envelope equations describe a mode. Unresolved cell-to-cell modes can have the lowest threshold.
- `solve_bragg` and `solve_coupling` follow the mode that overlaps the active layers, so a thick contact layer no longer replaces the laser mode. Pass `mode` to choose another. They raise an error when the laser mode misses the patterned layer.
- `solve_finite` and `solve_lasing` no longer slow down about tenfold on machines with four or more cores, where the threads of NumPy and SciPy competed.
- `solve_finite` is two to three times faster when many modes lie at almost the same distance from the target. Other requests take as long as before.
- `solve_far_field` uses the exact transverse wavevector k·sin θ instead of k·tan θ and stays valid up to grazing angles. `FarField` has a new `z` component, which its intensity includes. The Liang 2012 beam widths change by about 0.01%.
- `FarField.divergence` raises an error when the angle steps are too coarse for the cavity, instead of returning a width that can be 2.5 times too large. `solve_far_field(mode)` chooses the angles from the cavity size and wavelength.
