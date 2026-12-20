# runmat-analysis-fea

`runmat-analysis-fea` holds the finite element numerics behind RunPhysics: element formulations, assembly, constraint and connector handling, solve orchestration, result recovery and diagnostics. It assembles solid (Tet4 and Tet10), beam and shell elements and solves the systems through `runmat-sparse-solvers`, with GPU multigrid preconditioning through `runmat-sparse-accelerate` where a device is available. The execution layer (`runmat-analysis-execution`) calls into it for each procedure of a study.

This crate is part of RunPhysics, RunMat's simulation product. Most users want RunPhysics itself, or the `runmat` command-line tool (`runmat run study.fea`), instead. The API is internal to RunMat: it changes between releases without notice and is not stable for outside use.

## Physics and procedures

The capability ledger at `docs/simulation/ledger.json` sets what runs in a release. Procedures with ledger status `release`:

- Structural: static, modal, prestressed modal, buckling, transient, harmonic, prestressed harmonic and nonlinear (plasticity and surface contact with friction), plus modal-reduced transient, harmonic, response-spectrum and random-response analysis.
- Thermal: steady and transient conduction.
- Electromagnetic: electrostatic, conduction and magnetostatic analysis, harmonic edge-element Maxwell analysis, and quasi-static transmission-line parameters of board cross-sections.
- Acoustic: harmonic, modal and transient.
- Fluid: steady and transient incompressible laminar flow.
- Coupled: thermomechanical static and nonlinear; electrothermal, conjugate heat transfer and fluid-structure interaction, each static and transient.

Pending in this release: electromagnetic transient and nonlinear analysis; acoustic static and nonlinear; fluid harmonic, nonlinear, periodic, porous, non-Newtonian and species transport; thermomechanical transient and harmonic; the harmonic and nonlinear forms of electrothermal, conjugate heat transfer and fluid-structure interaction. The [validation status](https://runphysics.com/docs/simulation/validation/status) page lists every capability and its status.

## Part of RunPhysics

RunPhysics runs finite element and multiphysics studies on exact CAD geometry. It shares one runtime, matrix and GPU math layer, parallel and distributed execution layer, and sign-in with RunMat and CompileCAD.

- Product: https://runphysics.com
- Docs: https://runphysics.com/docs/simulation/physics
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
