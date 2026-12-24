---
description: Every .fea analysis procedure by physics family (static, modal, transient, harmonic, buckling, response spectrum, random response, nonlinear) with fields, domains and state flow.
keywords: [analysis procedures, structural modal, transient analysis, harmonic response, buckling, response spectrum, random vibration, nonlinear analysis, state transfer]
doc_type: language-reference
examples: [cantilever-static, tuning-fork-modal]
---
# Procedures

An analysis step is an `analysis <name> { … }` block in a study. It holds exactly one procedure block, `<family> <procedure> { <fields> }`, plus optional `retain`, `accuracy`, `load_cases` and `initial_conditions` members. Steps run in dependency order; `after analysis.<step>` orders a step after another, and a state binding (`basis = analysis.modes.state.basis`) makes one step consume another's result.

```fea fragment
analysis modes {
    structural modal { modes = 12 }
    retain basis
}

analysis response after analysis.modes {
    structural modal_harmonic {
        basis = analysis.modes.state.basis
        frequencies = [50 Hz, 100 Hz, 150 Hz]
    }
}
```

## Families and procedures

The table below is generated from the capability ledger, the same source as the compiler's table of family and procedure pairs. `runmat check` applies that table, so a combination the family does not run is reported at its line before anything is meshed.

<!-- ledger:families-and-procedures -->

| Family | Runs in this release | Planned |
| --- | --- | --- |
| Structural mechanics | static, modal, prestressed modal, buckling, transient, harmonic, prestressed harmonic, nonlinear, impact, transient (modal superposition), harmonic (modal superposition), prestressed harmonic (modal superposition), response spectrum (modal superposition), random response (modal superposition) | none |
| Heat transfer | static, transient | none |
| Electromagnetics | static, harmonic, line parameters | transient, nonlinear |
| Acoustics | harmonic, modal, transient | static, nonlinear |
| Fluid flow | static, transient | harmonic, nonlinear |
| Thermomechanical | static, nonlinear | transient, harmonic |
| Electrothermal | static, transient | harmonic, nonlinear |
| Conjugate heat transfer | static, transient | harmonic, nonlinear |
| Fluid–structure interaction | static, transient | harmonic, nonlinear |

Modal superposition reuses a retained modal basis; every other entry solves the full system directly.

<!-- /ledger:families-and-procedures -->

## What each procedure solves

With $\mathbf K$, $\mathbf M$ and $\mathbf C_d$ the assembled stiffness, mass and damping matrices and $\mathbf f$ the load vector:

| Procedure | Equation | Independent domain |
| --- | --- | --- |
| `static` (`steady`) | $\mathbf K \mathbf u = \mathbf f$ | none |
| `modal` | $(\mathbf K - \omega_i^2 \mathbf M)\,\boldsymbol\phi_i = \mathbf 0$, for the lowest `modes` pairs | mode count |
| `transient` | $\mathbf M \ddot{\mathbf u} + \mathbf C_d \dot{\mathbf u} + \mathbf K \mathbf u = \mathbf f(t)$ (first order, $\mathbf C \dot{\mathbf T} + \mathbf K \mathbf T = \mathbf q(t)$, for heat transfer) | time |
| `harmonic` | $(\mathbf K + i\omega \mathbf C_d - \omega^2 \mathbf M)\,\hat{\mathbf u} = \hat{\mathbf f}(\omega)$ | frequency list |
| `buckling` | $(\mathbf K + \lambda_i \mathbf K_\sigma)\,\boldsymbol\phi_i = \mathbf 0$, with $\mathbf K_\sigma$ the geometric stiffness of a preload | mode count |
| `nonlinear` | $\mathbf r(\mathbf u, \lambda) = \mathbf f_\text{int}(\mathbf u) - \lambda \mathbf f = \mathbf 0$, solved by Newton iteration over the load factor $\lambda$ | load factor |
| `impact` | $\mathbf M \ddot{\mathbf u} = \mathbf f_\text{ext} + \mathbf f_\text{contact} - \mathbf f_\text{int}(\mathbf u)$ at finite strain, by explicit central differences | time |
| modal-reduced forms | the same equations projected onto a retained modal basis, $\mathbf u \approx \boldsymbol\Phi \mathbf q$ | as above |

Each family's [physics reference](../../physics/index.md) states its weak form, element matrices, solver and recovery.

## Structural procedures

| Procedure block | Fields | Publishes |
| --- | --- | --- |
| `structural static` | none | `primary` (displacement state) |
| `structural preload` | none; the step's loads are the preload | `geometric_stiffness` |
| `structural modal` | `modes` (positive integer); optional `residual_vectors` (one to three global directions, `[[0, 0, 1]]`); optional `solver = auto` (default), `factorization` or `iterative` | `modal_basis` |
| `structural transient` | `start_time`, `end_time`, `time_step` | `primary` |
| `structural modal_transient` | `basis`, `start_time`, `end_time`, `time_step` | `primary` |
| `structural harmonic` | `frequencies` | `primary` |
| `structural modal_harmonic` | `basis`, `frequencies`; optional `static_correction = applied_loads` or `off` (default) | `primary` |
| `structural prestressed_modal` | `prestress`, `modes`; optional `residual_vectors` and `solver` | `modal_basis` |
| `structural buckling` | `prestress`, `modes` | buckling modes |
| `structural prestressed_harmonic` | `prestress`, `frequencies`; optional `basis` (modal reduction instead of a direct solve) and, with `basis`, `static_correction` | `primary` |
| `structural modal_response_spectrum` | `basis`, `spectra = [model.response_spectrum.<name>, …]` | `primary` |
| `structural random_response` | `basis`, `excitation = model.random_excitation.<name>`, `modal_damping_ratio` (number), `minimum_cumulative_mass_ratio` (number) | `primary` |
| `structural impact` | `end_time`, `output_interval`; optional `added_mass_limit`, `drop { … }` and `part_contact { … }` | fields and histories over time ([below](#impact-fields)) |
| `structural nonlinear` | `start_load_factor`, `end_load_factor`; optional `kinematics = small_strain` (default) or `large_deformation` | `primary` |

### Impact fields

`structural impact` solves a drop, a collision or another event of milliseconds with contact. It runs as a study's only analysis, on tetrahedral solids, on the CPU threads of the machine that runs the study.

```fea fragment
analysis drop {
    structural impact {
        end_time = 1 ms
        output_interval = 0.02 ms
        drop {
            height = 1 m
            down = [0, -0.6, -0.8]
            friction = 0.3
        }
        part_contact { friction = 0.2 }
    }
}
```

| Field | Type | Rule |
| --- | --- | --- |
| `end_time` | time | Simulated time from the instant of first contact. |
| `output_interval` | time | Time between published states. It divides `end_time` exactly. The solver chooses its own, much shorter, time step. |
| `added_mass_limit` | number, 0 to 1 | Largest share of the model's mass the solver may add to the smallest elements to lengthen the time step. No mass is added when it is not written. |
| `drop.height` or `drop.speed` | length or velocity | The height the lowest point falls from rest, or the speed at the floor. One of the two. A height $h$ gives the speed $\sqrt{2gh}$. |
| `drop.down` | three numbers | The direction of the fall in model coordinates. It sets the orientation of the part: the floor is normal to it and touches the part's lowest point. |
| `drop.friction` | number, at least 0 | Coulomb coefficient of the floor. Without it the floor is frictionless. |
| `drop.gravity` | acceleration | Standard gravity when it is not written. |
| `part_contact.friction` | number, at least 0 | The block turns on contact between every two parts that are not bonded directly to each other, with this Coulomb coefficient; without the member, contact is frictionless. |

An impact takes `structural.fixed`, `structural.symmetry` on faces normal to a model axis, `structural.tie`, `contact.frictionless` and `contact.coulomb` interfaces, initial velocities, and the material groups `elastic`, `plastic` and `rayleigh_damping`. Loads other than the drop's gravity are a check error. Without `drop`, there is no floor: give the parts initial velocities.

The outputs are `field.node.displacement`, `velocity`, `acceleration` and `reaction_force`, and `field.element.stress`, `strain` and `von_mises_stress`, at the end time or as histories. Every run also publishes the equivalent plastic strain and contact pressure at each output time, the force on the floor and across each interface, the acceleration of and net force on each part, and the energy balance.

### Static solver

A `structural static` step on a tetrahedral solid solves with conjugate gradients and an algebraic multigrid preconditioner when that plan fits the memory the run is admitted to use, and otherwise with a sparse Cholesky factorization. Multigrid needs every element's stiffness block to pass a rigidity margin, which the solver checks during assembly. When elements fall below it, the automatic solver solves with the factorization within the same memory ceiling, and within the memory a worker pool reserved for the run, and reports the `FEA_ELASTIC_RIGIDITY_FALLBACK_DIRECT` warning, which names the number of refused elements and the first few element ids with their energy ratios and the margin. When the factorization does not fit either, the run is refused with an error that names both reasons. A run that explicitly requests the multigrid preconditioner is refused with `FEA_ELASTIC_RIGIDITY_REFUSED` instead.

### Modal eigensolver

`solver` chooses how a modal extraction computes its modes:

- `auto` (the default): the resource plan uses shift-invert block Lanczos on a sparse factorization when that plan fits the memory the run is admitted to use, and otherwise block LOBPCG with a multigrid preconditioner when that plan fits.
- `factorization`: shift-invert block Lanczos only.
- `iterative`: block LOBPCG only. It holds no factorization, so it fits models whose factor does not.

Both methods prove that no mode below the highest reported one was missed (a Sturm inertia count) and qualify each mode on the same accuracy criterion. When the plan for a required method does not fit the admitted memory, the run is refused before solving, and the error names the bytes the study needs and the bytes the budget offers. The solver does not switch to the other method.

```fea fragment
analysis modes {
    structural modal {
        modes = 6
        solver = iterative
    }
}
```

### Modal truncation and residual vectors

A modal-reduced step solves in the space its basis spans: the retained modes, then any residual vectors, then any static correction. The solver accepts the step when the reduced equations meet the step's relative accuracy tolerance. It then evaluates the full-order equilibrium of the expanded response and publishes the largest relative imbalance as the modal truncation measure (`modal_truncation_balance_error` in `fea.results`, with the frequency where it occurs). That measure reports how much response the reduced space leaves out. It is published for every modal-reduced sweep and is not compared with the algebraic tolerance. A direct solve is accepted on its full-order balance and reports it as `max_frequency_balance_error`.

Two enrichments shrink the truncation measure:

- `residual_vectors = [[0, 0, 1], …]` on `structural modal` or `structural prestressed_modal` adds, for each global direction, the static response to a unit acceleration in that direction with the retained modes removed. Use it for base excitation and inertia loading.
- `static_correction = applied_loads` on a modal-reduced frequency step adds the static response to the step's applied load (real and imaginary parts at the sweep's reference frequency), with the retained shapes removed. The reduced space then contains the exact quasi-static response, so the truncation measure falls sharply below the first retained mode. Use it for concentrated or surface loads.

```fea fragment
analysis modes {
    structural modal { modes = 8 }
    retain basis
}

analysis response after analysis.modes {
    structural modal_harmonic {
        basis = analysis.modes.state.basis
        frequencies = [20, 40, 60] Hz
        static_correction = applied_loads
    }
}
```

`structural nonlinear` runs as a study's single step, and inside a procedure graph (after a preload, before a modal step) [not yet in the current release](pending:structural.nonlinear.sequence).

## Thermal procedures

| Procedure block | Fields | Publishes |
| --- | --- | --- |
| `thermal steady` | optional `heat_source = analysis.<em-step>.state.<s>` | `primary` (temperature state) |
| `thermal transient` | `start_time`, `end_time`, `time_step`; optional `heat_source` | `primary` |

`heat_source` heats the thermal step with the Joule loss density of an upstream `electromagnetic harmonic` step (induction heating).

## Electromagnetic procedures

| Procedure block | Fields |
| --- | --- |
| `electromagnetic static` | none; the model's `electromagnetic { equation = … }` selects electrostatics, DC conduction or magnetostatics |
| `electromagnetic harmonic` | `frequencies` |
| `electromagnetic transient` [not yet in the current release](pending:electromagnetic.transient) | `start_time`, `end_time`, `time_step` |
| `electromagnetic nonlinear` [not yet in the current release](pending:electromagnetic.nonlinear) | `start_load_factor`, `end_load_factor` |
| `electromagnetic line_parameters` | none; the `cross_section` geometry carries the stackup and traces ([trace impedance](../../physics/trace-impedance.md)) |

## Acoustic procedures

| Procedure block | Fields |
| --- | --- |
| `acoustic harmonic` | `frequencies` |
| `acoustic modal` | `modes` |
| `acoustic transient` | `start_time`, `end_time`, `time_step` |
| `acoustic static` [not yet in the current release](pending:acoustic.static) | none |
| `acoustic nonlinear` [not yet in the current release](pending:acoustic.nonlinear) | `start_load_factor`, `end_load_factor` |

## Fluid procedures

| Procedure block | Fields |
| --- | --- |
| `fluid steady` | none |
| `fluid transient` | `start_time`, `end_time`, `time_step` |
| `fluid harmonic` [not yet in the current release](pending:fluid.harmonic) | `frequencies` |
| `fluid nonlinear` [not yet in the current release](pending:fluid.nonlinear) | `start_load_factor`, `end_load_factor` |

## Coupled procedures

| Procedure block | Fields |
| --- | --- |
| `thermomechanical preload` | `temperature = analysis.<thermal-step>.state.<s>`; solves the thermal stress of that temperature as the last step, or publishes `geometric_stiffness` for prestressed modal, buckling and harmonic steps |
| `thermomechanical steady` | none |
| `thermomechanical nonlinear` | `start_load_factor`, `end_load_factor` |
| `thermomechanical transient` [not yet in the current release](pending:thermomechanical.transient) | `start_time`, `end_time`, `time_step` |
| `thermomechanical harmonic` [not yet in the current release](pending:thermomechanical.harmonic) | `frequencies` |
| `electrothermal steady`, `electrothermal transient` | none; time fields for `transient` |
| `electrothermal harmonic` [not yet in the current release](pending:electrothermal.harmonic) | `frequencies` |
| `electrothermal nonlinear` [not yet in the current release](pending:electrothermal.nonlinear) | `start_load_factor`, `end_load_factor` |
| `conjugate_heat_transfer steady`, `conjugate_heat_transfer transient` | none; time fields for `transient` |
| `conjugate_heat_transfer harmonic` [not yet in the current release](pending:conjugate-heat-transfer.harmonic) | `frequencies` |
| `conjugate_heat_transfer nonlinear` [not yet in the current release](pending:conjugate-heat-transfer.nonlinear) | `start_load_factor`, `end_load_factor` |
| `fluid_structure_interaction steady`, `fluid_structure_interaction transient` | none; time fields for `transient` |
| `fluid_structure_interaction harmonic` [not yet in the current release](pending:fluid-structure-interaction.harmonic) | `frequencies` |
| `fluid_structure_interaction nonlinear` [not yet in the current release](pending:fluid-structure-interaction.nonlinear) | `start_load_factor`, `end_load_factor` |

`static` and `steady` are the same procedure; use whichever reads naturally for the family.

## Domains

No procedure infers its domain from a signal, an output or another step; each states it:

| Field | Type | Rule |
| --- | --- | --- |
| `start_time`, `end_time` | time | $0 \le t_\text{start} < t_\text{end}$. |
| `time_step` | time | Positive, and divides $t_\text{end} - t_\text{start}$ exactly. |
| `frequencies` | list of frequencies | Finite, nonnegative, nonempty and strictly increasing, such as `[10 Hz, 20 Hz, 50 Hz]`. |
| `modes` | positive integer | Number of eigenpairs, from the lowest. |
| `start_load_factor`, `end_load_factor` | numbers | Finite and increasing; the load is scaled by the factor. |

## State flow

Each step publishes typed states: a displacement or temperature state (`primary`), a modal basis (`modal_basis`), a preload's geometric stiffness (`geometric_stiffness`). `retain <name>` publishes a step's state under a chosen name, so `retain basis` after `structural modal` publishes `analysis.<step>.state.basis`.

A consuming step names the state it needs:

```fea fragment
analysis preload { structural preload {} }

analysis modes after analysis.preload {
    structural prestressed_modal {
        prestress = analysis.preload.state.geometric_stiffness
        modes = 6
    }
    retain basis
}

analysis response after analysis.modes {
    structural prestressed_harmonic {
        prestress = analysis.preload.state.geometric_stiffness
        basis = analysis.modes.state.basis
        frequencies = [60 Hz]
    }
}
```

The checker verifies each binding: the producer exists, the state kind matches, the producer runs on the same mesh and solution space, and the state is complete and persisted. `after` orders steps; it does not replace a state binding. Every state binding adds its own dependency, so a step that consumes two producers waits for both.

## Members of every analysis step

| Member | Form | Meaning |
| --- | --- | --- |
| `retain <name>` | statement | Publishes the step's state under `<name>`. |
| `load_cases = [load_case.<a>, …]` | list | The load cases this step applies. `[]` applies none; omitting it applies the model's load cases. Supports and prescribed values always apply. |
| `initial_conditions = [model.initial.<a>, …]` | list | Initial state for a step that starts from one, such as a transient step. See [initial conditions](../../constraints/initial-conditions.md). |
| `accuracy { algebraic_measure = <measure>; algebraic_relative_tolerance = <number> }` | block | The step's mandatory algebraic accuracy check. Both members are optional, and at least one is required. `algebraic_relative_tolerance` is strictly between 0 and 1. It sets solver stopping and the check on the computed solution; it does not bound discretization error. See [algebraic accuracy](#algebraic-accuracy). |

```fea fragment
analysis heat_up {
    thermal transient {
        start_time = 0 s
        end_time = 60 s
        time_step = 0.5 s
    }
    load_cases = [load_case.heater_on]
    initial_conditions = [model.initial.ambient]
    accuracy { algebraic_relative_tolerance = 1e-8 }
}
```

### Algebraic accuracy

Every analysis step checks that its computed solution satisfies the assembled equations. `algebraic_measure` selects the measure the check uses:

- `backward_error`: the normwise backward error in the ∞-norm. For a linear system it is ‖b − A x‖ / (‖A‖ ‖x‖ + ‖b‖). For a mode with eigenvalue λ and shape x it is ‖K x − λ M x‖ / ((‖K‖ + |λ| ‖M‖) ‖x‖). It is the smallest relative change to the operators (and load) for which the computed answer is exact. It does not grow with mesh refinement or conditioning, so one tolerance means the same thing on a coarse and a fine model. The default tolerance is 1e-12. Double-precision direct solvers and converged iterative solvers reach about 1e-16 in this measure, and evaluating `A x` itself is uncertain by up to a few 1e-14 for quadratic solid elements.
- `relative_residual`: the Euclidean residual relative to the terms that form it, ‖b − A x‖ / ‖b‖, or ‖K x − λ M x‖ / (‖K x‖ + |λ| ‖M x‖) for a mode. The default tolerance is 1e-8. In double precision this measure cannot go below about 1e-16 × the condition number, so on a fine mesh it can reject a correct solution.

Structural modal and prestressed modal steps use `backward_error` by default. Every mode publishes both numbers: `modal.backward_error` and `modal.residual_norm` (the relative residual). The step's measure decides which one is checked. A study output reads the backward errors as `analysis.<step>.field.mode.backward_error`, one value per mode; reading the residual norms as `field.mode.residual` is [not yet in the current release](pending:output.mode-eigenvalue-participation-residual). The other procedures check `relative_residual` in this release, and setting `algebraic_measure = backward_error` on them is an error.

| Procedure | Algebraic check in this release | Published |
| --- | --- | --- |
| `structural modal`, `structural prestressed_modal` | backward error of each mode, 1e-12 | `modal.backward_error` and `modal.residual_norm` per mode; diagnostics `FEA_MODAL_ACCURACY` and `FEA_MODAL_CONVERGENCE` |
| `structural static`, `structural harmonic`, `structural transient`, `structural prestressed_harmonic` | relative residual of the solved equations, 1e-8 | `structural.residual_norm` |
| `structural nonlinear` | relative residual of every Newton correction solve, 1e-8 | the largest correction residual in the numerical receipt |
| `thermal` steady, transient and nonlinear steps | relative residual of every accepted linear solve, 1e-8 | the largest linear residual in the numerical receipt |
| `electrical` static steps | relative residual of the lifted linear system, 1e-8 | `linear_relative_residual` in the numerical receipt |
| `magnetic` static steps | relative physical and gauge residuals, 1e-8 | the numerical receipt |
| `structural buckling` | relative residual of each mode | the buckling modes' backward errors are computed but not checked |

The engineering checks are separate from this table and keep their own criteria: mesh convergence, modal mass capture, energy balance, Newton force balance and the fluid scaled residuals.

The backward-error check for every algebraic solve is [not yet in the current release](pending:accuracy.backward-error-every-solve). Static, thermal, electrostatic, magnetostatic and harmonic solves, each transient step and each Newton linearization will check η = ‖b − A x‖ / (‖A‖ ‖x‖ + ‖b‖) at 1e-12 by default and publish it beside the relative residual. `algebraic_measure = relative_residual` will keep the current check.

Setting `algebraic_measure` resets the tolerance to that measure's default, and `algebraic_relative_tolerance` then replaces it:

```fea fragment
analysis modes {
    structural modal { modes = 6 }
    accuracy {
        algebraic_measure = relative_residual
        algebraic_relative_tolerance = 1e-6
    }
}
```

## Response spectrum and random response

```fea source=modal-response-spectrum.fea
    analysis modes {
        structural modal { modes = 30 }
        retain basis
    }
    analysis response_spectrum after analysis.modes {
        structural modal_response_spectrum {
            basis = analysis.modes.state.basis
            spectra = [model.response_spectrum.qualification_x]
        }
    }
```

The spectrum is a model declaration (`response_spectrum <name> { … }`), and a random excitation a `random_excitation <name> { … }` power spectral density; both are referenced from the step. The full studies are `docs/simulation/examples/modal-response-spectrum.fea` and `docs/simulation/examples/modal-random-response.fea`; the [modal and response spectrum guide](../guides/modal-and-response-spectrum-study.md) runs the first.

## Read next

- [Operations and output queries](./operations-and-output-queries.md)
- [Operation reference](../../operation-reference.md)
