# FEA-IMPACT-DYNAMICS-001: Drop and impact by explicit dynamics with contact

1 PASS, 5 PARTIAL, 0 FAIL, 1 OPEN, 0 TAGGED. Generated; do not edit.

## references

Evidence kind: IndependentReference. Criterion: Match wave theory for bars on a wall and against each other, Hertz's force and contact time for a sphere, Coulomb sliding, and the published shape of a copper Taylor bar.

| Formulation | Mesh | Execution | Status | Tests (boundary) |
|---|---|---|---|---|
| structural_impact | tet4 | numerical_kernel | PARTIAL | `runmat-analysis-fea[test:impact_verification]::linear_elements_do_not_lock_in_the_taylor_bar` (crates/runmat-analysis/fea/tests/impact_verification.rs:434) - The same bar with linear elements. |
| structural_impact | tet10 | numerical_kernel | PARTIAL | `runmat-analysis-fea[test:impact_verification]::elastic_bar_on_a_rigid_wall_follows_wave_theory` (crates/runmat-analysis/fea/tests/impact_verification.rs:128) - One-dimensional elastic waves in one bar; no plastic flow.<br>`runmat-analysis-fea[test:impact_verification]::equal_elastic_bars_exchange_velocities` (crates/runmat-analysis/fea/tests/impact_verification.rs:174) - Contact between two deformable bodies with matching end faces.<br>`runmat-analysis-fea[test:impact_verification]::sphere_impact_follows_hertz` (crates/runmat-analysis/fea/tests/impact_verification.rs:254) - Frictionless elastic contact at 1 m/s, where the contact radius is 4 % of the ball radius.<br>`runmat-analysis-fea[test:impact_verification]::copper_taylor_bar_matches_published_shape` (crates/runmat-analysis/fea/tests/impact_verification.rs:423) - Linear hardening with the struck face held on the wall, as in the published solutions.<br>`runmat-analysis-fea[test:impact_verification]::friction_slows_a_sliding_block` (crates/runmat-analysis/fea/tests/impact_verification.rs:456) - Steady sliding on the floor; stick is not covered. |

## balance

Evidence kind: PhysicalBalance. Criterion: The floor's impulse and the weight equal the change of momentum, and separately computed kinetic, elastic, plastic, viscous, contact and friction energies balance the energy put in. A run whose residual exceeds 5 percent fails.

| Formulation | Mesh | Execution | Status | Tests (boundary) |
|---|---|---|---|---|
| structural_impact | tet4 | numerical_kernel | OPEN |  |
| structural_impact | tet10 | numerical_kernel | PARTIAL | `runmat-analysis-fea[test:impact_verification]::corner_drop_balances_energy_and_momentum` (crates/runmat-analysis/fea/tests/impact_verification.rs:489) - One corner drop with friction, plastic flow and gravity.<br>`runmat-analysis-fea[test:impact_verification]::parts_that_rest_on_each_other_stay_at_rest` (crates/runmat-analysis/fea/tests/impact_verification.rs:564) - Two elastic blocks that touch, one smaller than the other, with aligned and with shifted meshes, at rest relative to each other. Contact adds no energy and no f...<br>`runmat-analysis-fea[test:impact_verification]::only_directly_joined_parts_pass_through_each_other` (crates/runmat-analysis/fea/tests/impact_verification.rs:591) - A block thrown at another block: contact between all bodies stops it, unless the two are listed as joined. Being joined to a third body changes nothing. |

## material_laws

Evidence kind: IndependentReference. Criterion: Rate and temperature hardening laws follow their definitions, plastic flow carries the flow stress of its rate, and a rigid rotation only turns the stress.

| Formulation | Mesh | Execution | Status | Tests (boundary) |
|---|---|---|---|---|
| structural_impact | mesh_independent | numerical_kernel | PARTIAL | `runmat-analysis-fea[lib]::physics::structural::impact::tests::rate_and_temperature_laws_follow_their_definitions` (crates/runmat-analysis/fea/src/physics/structural/impact/tests/mod.rs:77) - One material point; see the test name for the property.<br>`runmat-analysis-fea[lib]::physics::structural::impact::tests::steady_stretching_carries_the_flow_stress_of_its_rate` (crates/runmat-analysis/fea/src/physics/structural/impact/tests/mod.rs:98) - One material point; see the test name for the property.<br>`runmat-analysis-fea[lib]::physics::structural::impact::tests::turning_the_part_while_it_deforms_only_turns_the_stress` (crates/runmat-analysis/fea/src/physics/structural/impact/tests/mod.rs:127) - One material point; see the test name for the property. |

## thread_invariance

Evidence kind: ExecutionEquivalence. Criterion: Results do not depend on the number of threads.

| Formulation | Mesh | Execution | Status | Tests (boundary) |
|---|---|---|---|---|
| structural_impact | tet10 | parallel_cpu | PASS | `runmat-analysis-fea[test:impact_verification]::thread_count_does_not_change_results` (crates/runmat-analysis/fea/tests/impact_verification.rs:535) - One and seven threads give identical numbers. |

## public_study

Evidence kind: PublicRun. Criterion: A dropped assembly authored in .fea checks, runs and publishes fields, part accelerations and forces, floor force and energy histories; a load the solver would not apply is a check error.

| Formulation | Mesh | Execution | Status | Tests (boundary) |
|---|---|---|---|---|
| structural_impact | tet10 | public_study | PARTIAL | `runmat[test:typed_fea_geometry_cli]::structural_impact::dropped_assembly_publishes_part_loads_and_a_closed_energy_balance` (crates/runmat-cli/tests/typed_fea_geometry_cli/structural_impact.rs:138) - A two-part drop from authored parts to published histories.<br>`runmat[test:typed_fea_geometry_cli]::structural_impact::an_impact_reports_loads_it_would_not_apply` (crates/runmat-cli/tests/typed_fea_geometry_cli/structural_impact.rs:205) - A traction in an impact study is a check error. |

