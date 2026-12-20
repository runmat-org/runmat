# FEA-FLUID-TURBULENCE-001: Reynolds-averaged turbulent flow with the k-omega SST model

0 PASS, 0 PARTIAL, 0 FAIL, 8 OPEN, 0 TAGGED. Generated; do not edit.

## wall_distance

Evidence kind: IndependentReference. Criterion: The shared wall-distance field reproduces d = R - r in a circular pipe within 2 % of R away from the axis, and is exactly zero on wall faces.

| Formulation | Mesh | Execution | Status | Tests (boundary) |
|---|---|---|---|---|
| shared_infrastructure | tet4 | numerical_kernel | OPEN |  |

## bounded_transport

Evidence kind: AccuracyAcceptance. Criterion: The scalar transport assembly for k and omega keeps both fields positive on every cell from any positive start, with an M-matrix operator (upwind or bounded convection, sources linearised into a positive diagonal).

| Formulation | Mesh | Execution | Status | Tests (boundary) |
|---|---|---|---|---|
| incompressible_turbulent_steady | tet4 | numerical_kernel | OPEN |  |

## pipe_friction

Evidence kind: IndependentReference. Criterion: Fully developed pipe flow at Re 5,000, 10,000, 20,000 and 50,000 reproduces the Darcy friction factor of the Blasius (Re <= 1e5) and Petukhov/Gnielinski correlations within 10 %, with the first-cell y+ reported.

| Formulation | Mesh | Execution | Status | Tests (boundary) |
|---|---|---|---|---|
| incompressible_turbulent_steady | tet4 | numerical_kernel | OPEN |  |
| incompressible_turbulent_steady | tet4 | public_study | OPEN |  |

## backward_facing_step

Evidence kind: IndependentReference. Criterion: The Driver and Seegmiller backward-facing step (Re_h about 37,500, expansion ratio 1.125) reattaches at x_r/h = 6.26 within 10 %.

| Formulation | Mesh | Execution | Status | Tests (boundary) |
|---|---|---|---|---|
| incompressible_turbulent_steady | tet4 | numerical_kernel | OPEN |  |
| incompressible_turbulent_steady | tet4 | public_study | OPEN |  |

## laminar_limit

Evidence kind: AccuracyAcceptance. Criterion: With turbulence on, the Re 40 pipe reproduces the laminar pressure drop within 1 % and the eddy viscosity stays below 1 % of the molecular viscosity.

| Formulation | Mesh | Execution | Status | Tests (boundary) |
|---|---|---|---|---|
| incompressible_turbulent_steady | tet4 | numerical_kernel | OPEN |  |
| incompressible_turbulent_steady | tet4 | public_study | OPEN |  |

