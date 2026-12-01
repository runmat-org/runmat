# FEA-EM-LINE-001: Trace impedance from board cross-sections

0 PASS, 5 PARTIAL, 0 FAIL, 0 OPEN, 0 TAGGED. Generated; do not edit.

## line_parameters

Evidence kind: IndependentReference. Criterion: Single lines: Z0, εeff, delay, C and L of surface microstrip and stripline agree with Hammerstad–Jensen (zero-thickness microstrip, within 0.5 %), Cohn's exact stripline form (within 0.3 %) and the IPC-2141A microstrip and stripline forms inside their stated ranges (within 5 %). A homogeneous dielectric gives εeff = εr exactly.

| Formulation | Mesh | Execution | Status | Tests (boundary) |
|---|---|---|---|---|
| quasi_static_tem | tri3 | numerical_kernel | PARTIAL | `runmat-analysis-fea[lib]::physics::electrical::cross_section::tests::microstrip_matches_hammerstad_jensen` (crates/runmat-analysis/fea/src/physics/electrical/cross_section/tests.rs:98) - Zero-thickness surface microstrip, w/h = 0.5 to 4 and εr 2.2 to 9.8 on the default mesh: Z0 and εeff against Hammerstad and Jensen within 0.5 %; not thick or ma...<br>`runmat-analysis-fea[lib]::physics::electrical::cross_section::tests::stripline_matches_cohn_exact_forms` (crates/runmat-analysis/fea/src/physics/electrical/cross_section/tests.rs:130) - Zero-thickness centred stripline, w/b = 0.2 to 1: Z0 against Cohn's exact conformal-mapping form within 0.3 %.<br>`runmat-analysis-fea[lib]::physics::electrical::cross_section::tests::microstrip_and_stripline_agree_with_ipc_2141a_inside_their_ranges` (crates/runmat-analysis/fea/src/physics/electrical/cross_section/tests.rs:187) - Thick-copper surface microstrip and symmetric stripline inside the IPC-2141A stated ranges: Z0 within the 5 % tolerance set for these empirical forms. |

## pair_parameters

Evidence kind: IndependentReference. Criterion: Pairs: the 2×2 per-length C and L matrices are symmetric; odd- and even-mode impedances of edge-coupled stripline agree with Cohn's exact coupled-strip forms within 0.3 %; Zdiff = 2 Zodd and Zcommon = Zeven / 2 for a symmetric pair; a homogeneous dielectric gives zero far-end coupling; a microstrip pair has distinct modal εeff and negative far-end coupling.

| Formulation | Mesh | Execution | Status | Tests (boundary) |
|---|---|---|---|---|
| quasi_static_tem | tri3 | numerical_kernel | PARTIAL | `runmat-analysis-fea[lib]::physics::electrical::cross_section::tests::stripline_matches_cohn_exact_forms` (crates/runmat-analysis/fea/src/physics/electrical/cross_section/tests.rs:130) - Zero-thickness edge-coupled stripline pairs: even- and odd-mode impedances against Cohn's exact forms within 0.3 %, Zdiff = 2 Zodd and Zcommon = Zeven / 2.<br>`runmat-analysis-fea[lib]::physics::electrical::cross_section::tests::microstrip_pair_couples_as_an_inhomogeneous_line` (crates/runmat-analysis/fea/src/physics/electrical/cross_section/tests.rs:270) - Surface microstrip pair: inhomogeneous dielectric gives distinct odd and even εeff, negative far-end coupling (inductive coupling dominates), Zdiff below twice ... |

## mesh_convergence

Evidence kind: SpatialConvergence. Criterion: Halving the edge element size three times changes Z0 of a thick-copper microstrip by successively smaller amounts, the last below 0.1 %; doubling the open-region enclosure changes Z0 by under 0.05 %.

| Formulation | Mesh | Execution | Status | Tests (boundary) |
|---|---|---|---|---|
| quasi_static_tem | tri3 | numerical_kernel | PARTIAL | `runmat-analysis-fea[lib]::physics::electrical::cross_section::tests::microstrip_impedance_converges_with_the_mesh_and_enclosure` (crates/runmat-analysis/fea/src/physics/electrical/cross_section/tests.rs:226) - A 35 µm-thick microstrip at w/h = 1.75: halving the edge size three times changes Z0 by successively smaller amounts, the last below 0.1 %, and doubling the enc... |

## cross_section_inputs

Evidence kind: SemanticRealization. Criterion: The stackup inputs act physically: conformal solder mask and coplanar ground lower Z0, a sloped etch sidewall raises it; malformed sections (overlapping traces, no return conductor, an etch angle with no far face, a missing or non-signal layer, εr below 1, a growth ratio outside (1, 2]) are rejected with the reason.

| Formulation | Mesh | Execution | Status | Tests (boundary) |
|---|---|---|---|---|
| quasi_static_tem | tri3 | numerical_kernel | PARTIAL | `runmat-analysis-fea[lib]::physics::electrical::cross_section::tests::stackup_inputs_change_impedance_the_physical_way` (crates/runmat-analysis/fea/src/physics/electrical/cross_section/tests.rs:305) - Solder mask, etch angle and coplanar ground each move Z0 the physical way (mask and coplanar ground lower it, a sloped sidewall raises it), the stackup's inner ... |

## public_study

Evidence kind: PublicRun. Criterion: A `.fea` study with a `cross_section` geometry, a triangle mesh and an `electromagnetic line_parameters` analysis checks and runs through `runmat check` and `runmat run`, takes its stackup inline or from a `.circuit.layout`, and publishes every output of this requirement; the 50 Ω microstrip and 100 Ω pair example runs with receipts.

| Formulation | Mesh | Execution | Status | Tests (boundary) |
|---|---|---|---|---|
| quasi_static_tem | tri3 | public_study | PARTIAL | `runmat[test:check_cli]::trace_impedance_example_publishes_the_microstrip_and_pair_impedances` (crates/runmat-cli/tests/check_cli.rs:259) - The page's trace-impedance example runs both studies through `runmat run`: the single-ended microstrip publishes Z0 within [49.7, 50.7] Ω and the edge-coupled p... |

