# Mixed FEM Stability in Poromechanics

**Mohammad Rezanejadnafouti** | Department of Civil Engineering, Case Western Reserve University

Educational finite element experiments examining pressure oscillations and numerical stability in mixed displacement–pore pressure formulations under nearly undrained and idealized incompressible conditions. The drivers use FEniCSx, UFL, PETSc and Gmsh-generated quadrilateral meshes.

The aim is to illustrate why the choice of interpolation matters, not to implement a pressure-stabilization scheme. The work is inspired by the Terzaghi example in White and Borja (2008), Section 5.1, and uses independent geometries, material parameters and time-step settings. It is not an exact reproduction of their numerical results.

## Interpolation choices

| Element | Displacement approximation | Pressure approximation | Role |
|---|---|---|---|
| Q4P4 (Q1–Q1) | Bilinear, 4 local nodes | Bilinear, 4 local nodes | Unstabilized equal-order comparison |
| Q9P4 (Q2–Q1) | Biquadratic, 9 local nodes | Bilinear, 4 local nodes | Mixed Taylor–Hood comparison |

In the incompressible limit, compatible displacement and pressure spaces are important for the discrete inf–sup (LBB) condition. The equal-order pair without stabilization can admit spurious pressure modes. The higher-order displacement pair performs better in these tests but does not automatically eliminate oscillations at a poorly resolved drainage boundary. No polynomial pressure projection or other stabilization term is implemented in these scripts.

## Repository structure

```text
Terzaghi-Uniform-Load/
    FEniCSx/
        terzaghi_uniform_load_q2q1_fenicsx.py
        terzaghi_uniform_load_q1q1_fenicsx.py
    Results/
Oedometer-Undrained-Limit/
    FEniCSx/
        oedometer_q4p4_vs_q9p4_fenicsx.py
    Results/
README.md
results_summary.csv
.gitignore
```

## Experiment 1 — Uniformly loaded Terzaghi-style column

The first two drivers solve the same small-strain, plane-strain saturated Biot problem using different displacement interpolation degrees and bilinear pressure. They use a single backward-Euler increment under a sudden traction, emphasizing early-time pressure response rather than long-time consolidation.

| Input | Value |
|---|---|
| Domain | 1 m × 1 m |
| Mesh | 10 × 10 quadrilaterals (100 cells, 121 geometry nodes) |
| Skeleton bulk / shear moduli | 100 MPa / 50 MPa |
| Solid constituent bulk modulus | 100 GPa |
| Fluid constituent bulk modulus | 20 GPa |
| Porosity | 0.35 |
| Biot coefficient / modulus | 0.999 / 41.68404 GPa |
| Intrinsic permeability | 1e−15 m² |
| Dynamic viscosity | 1e−3 Pa·s |
| Hydraulic mobility | 1e−12 m²/(Pa·s) |
| Applied traction | (0, −1 MPa) on the full top boundary |
| Mechanical constraints | Horizontal displacement fixed on both sides; vertical displacement fixed at bottom |
| Hydraulic conditions | Zero pressure at top; zero normal flux elsewhere |
| Gravity | Zero |
| Time increment | 1e−6 s; one step |

The governing mixed weak form contains the elastic equilibrium, pressure coupling, compressibility/storage and Darcy terms. Both drivers use PETSc direct LU and the same physical inputs. The boundary integration quadrature settings differ (degree 3 for Q2–Q1 and degree 12 for Q1–Q1), while the body integration degree is 3 in both. The top load is spatially uniform.

### Recorded first-step results

| Quantity | Q2–Q1 | Q1–Q1 |
|---|---:|---:|
| Minimum reported nodal pressure (MPa) | 0 | 0 |
| Maximum reported nodal pressure (MPa) | 1.264154 | 1.951307 |
| Maximum normalized pressure p/w | 1.264154 | 1.951307 |
| Maximum absolute residual on free DOFs | 5.820766e−11 | 8.003553e−11 |
| Displacement DOF norm | 9.474376e−4 | 1.676290e−4 |
| Pressure DOF norm | 1.071492e7 | 1.376809e7 |

Here w is the magnitude of the downward applied traction. Depth z is measured downward from the top surface. The dashed line p/w = 1 is an idealized near-undrained reference away from the drained boundary, not an exact analytic solution for the finite-compressibility inputs of these runs.

### Centerline pressure profiles

| Q2–Q1 / Q9P4 | Q1–Q1 / Q4P4 |
|---|---|
| ![Q2-Q1 near-undrained pressure profile](Terzaghi-Uniform-Load/Results/q2q1_centerline_pressure.png) | ![Q1-Q1 oscillatory pressure profile](Terzaghi-Uniform-Load/Results/q1q1_centerline_pressure.png) |

### Pressure distributions

| Q2–Q1 | Q1–Q1 |
|---|---|
| ![Q2-Q1 pore pressure field](Terzaghi-Uniform-Load/Results/q2q1_pressure_distribution.png) | ![Q1-Q1 alternating pressure bands](Terzaghi-Uniform-Load/Results/q1q1_pressure_distribution.png) |

The equal-order solution exhibits pronounced alternating pressure bands along the entire column. Its maximum pressure is about 95% above the nominal load magnitude. The Q2–Q1 result exhibits an overshoot of about 26% near the drained surface but remains close to the reference over most of the depth. The color plots use nodal values with Matplotlib's automatic pcolormesh shading, which extends the color cells slightly beyond the boundary grid; the actual domain is 1 m × 1 m. Each pressure plot has its own color range, so compare the numeric scales as well as the colors.

**A small assembled-equation residual is not a guarantee of a stable or physically reliable discrete pressure field.** Both linear solves produce small residuals in this comparison, while the pressure profiles clearly differ. The printed DOF norms are unweighted vector norms, not continuous L2 norms; the displacement spaces also have different sizes, so those norms should not be compared as physical deformation measures.

## Experiment 2 — Zero-mobility oedometer diagnostic

The third driver solves two small-column variants sequentially, with a zero hydraulic mobility idealization and no fluid-storage term. A checkerboard-shaped source is deliberately included only in the equal-order case to try to excite an otherwise unobserved spurious pressure mode.

| Input | Value |
|---|---|
| Domain | 0.05 m × 0.025 m |
| Mesh | 9 × 9 quadrilaterals (81 cells, 100 geometry nodes) |
| Young's modulus / Poisson's ratio | 30 MPa / 0.30 |
| Biot coefficient | 1 |
| Mobility / pressure storage | Zero / omitted |
| Applied traction | (0, −20 Pa) |
| Mechanical boundaries | Both displacement components fixed at base; lateral rollers enabled |
| Hydraulic boundaries | Top pressure constrained to zero; no-flow natural boundaries otherwise |
| Time increment | 1e−8 s; one step |
| Artificial source | Checkerboard pattern for Q4P4, dimensionless amplitude 0.2; no artificial source for Q9P4 |

The source is cellwise constant, alternating sign across the mesh. Because this perturbation is applied only to Q4P4, the two runs do **not** have identical right-hand sides. This is an illustrative failure/sensitivity diagnostic, not a controlled, identical-input convergence or inf–sup test. With zero mobility and no storage, the top pressure constraint remains in the discrete system, but no physical drainage through the domain takes place.

### Recorded outcome

| Quantity | Q4P4 / Q1–Q1 (perturbed) | Q9P4 / Q2–Q1 (unperturbed) |
|---|---:|---:|
| Minimum / maximum pressure (Pa) | inf / inf (invalid) | 0 / 25.35898 |
| Normalized pressure range | inf / inf (invalid) | 0 / 1.267949 |
| Maximum residual on free DOFs | nan (invalid) | 5.030698e−17 |
| Displacement DOF norm | inf (invalid) | 1.82654e−9 |
| Pressure DOF norm | inf (invalid) | 194.936 |
| Status | **Failed: nonfinite solution** | Finite solution |

![Original pressure profile comparison showing the failed Q4P4 panel and finite Q9P4 panel](Oedometer-Undrained-Limit/Results/q4p4_vs_q9p4_pressure_profile.png)

The left panel is blank because the recorded Q4P4 field contains nonfinite values, not because its pressure is zero or because a valid oscillatory profile was computed. These values are a numerical failure, not a prediction of physically infinite pore pressure. A singular or severely ill-conditioned discrete system is a possible explanation, but the matrix rank, spectrum and PETSc convergence reason were not independently checked. The source code continues to the Q9P4 run after the failed solve; successful script completion therefore does not imply both cases succeeded.

The Q9P4 run returns finite results with a small discrete residual and an overshoot near the constrained top. Its deformed mesh is displayed using the original **250,000× magnification**. Pressure slices are evaluated at the nearest available mesh column; the requested x/L labels need not coincide exactly with nodal coordinates.

| Q9P4 original and deformed mesh | Q9P4 pressure field |
|---|---|
| ![Q9P4 deformed mesh](Oedometer-Undrained-Limit/Results/q9p4_deformed_mesh.png) | ![Q9P4 finite pressure distribution](Oedometer-Undrained-Limit/Results/q9p4_pressure_distribution.png) |

See the [recorded failed-solve excerpt](Oedometer-Undrained-Limit/Results/solver_failure.txt) and [reported profile ranges](Oedometer-Undrained-Limit/Results/pressure_profile_ranges.csv). Failed output fields remain nonfinite in the summary; they are not replaced with zeros or estimated values.

## Running the scripts

Use an existing compatible FEniCSx/DOLFINx Python environment including UFL, Basix, mpi4py, PETSc/petsc4py, NumPy, Matplotlib, Gmsh, Meshio and XDMF/HDF5 support. The recorded runs were single-process executions; parallel robustness is not established.

From the repository root:

```bash
python Terzaghi-Uniform-Load/FEniCSx/terzaghi_uniform_load_q2q1_fenicsx.py
python Terzaghi-Uniform-Load/FEniCSx/terzaghi_uniform_load_q1q1_fenicsx.py
python Oedometer-Undrained-Limit/FEniCSx/oedometer_q4p4_vs_q9p4_fenicsx.py
```

The scripts generate PNG plots, Gmsh meshes and XDMF/HDF5 output in the working directory. Generated mesh and simulation data are ignored by Git. Keep paired XDMF/HDF5 files together for ParaView. Use caution when inspecting failed output: the nonfinite values are expected in the recorded Q4P4 diagnostic and must not be used as a physical result. Interactive plotting requires a working graphical backend.

## Verification scope

Three scripts provide four recorded cases: three finite computed fields (including the strongly oscillatory uniform-load Q1–Q1 field) and one failed diagnostic. The seven committed PNGs are the original output figures. The [summary CSV](results_summary.csv) reproduces the reported numeric values; inf and nan explicitly identify invalid results. The original computational equations, input data, solver parameters and experiment-specific disturbances are unchanged. Both uniform-load plotting helpers were corrected to group nominally coincident grid coordinates at eight rather than twelve decimal places, after the original plot failed to recognize a complete structured grid. This is a post-processing correction only. The source files were syntax-checked, and the computations were run in the author's local FEniCSx environment.

The evidence is a qualitative demonstration of the importance of mixed interpolation, not a formal inf–sup proof, a mesh/time-step convergence study, a complete reproduction of White and Borja's example, or validation of an implemented stabilization scheme. Their stabilized Q4P4s formulation is not present here. Future work could apply identical perturbations to both pairs, check matrix/solver diagnostics, and implement and validate pressure stabilization.

## Reference

White, J. A., & Borja, R. I. (2008). Stabilized low-order finite elements for coupled solid-deformation/fluid-diffusion and their application to fault zone transients. *Computer Methods in Applied Mechanics and Engineering*, 197(49–50), 4353–4366. [https://doi.org/10.1016/j.cma.2008.05.015](https://doi.org/10.1016/j.cma.2008.05.015).

See Section 5.1 for the reference Terzaghi example and the distinction between equal-order, higher-order, and stabilized interpolation. No published figure or third-party code is reproduced.

Software resources: [FEniCSx](https://fenicsproject.org/), [Gmsh](https://gmsh.info/), [Meshio](https://github.com/nschloe/meshio), [PETSc](https://petsc.org/).

**Contact:** mxr861@case.edu
