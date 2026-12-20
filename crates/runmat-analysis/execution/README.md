# runmat-analysis-execution

`runmat-analysis-execution` connects finite element studies to RunMat's shared execution services. For each procedure it turns a checked study into execution tasks with resource plans, runs geometry and input materialization, imports solver results, recovers fields and observations, evaluates accuracy and assessments, and publishes states and results as shared execution artifacts. It covers the structural procedures (static, modal, prestressed modal, buckling, transient, harmonic, nonlinear, response spectrum and random response), thermal, acoustic, fluid, electrical, magnetostatic and harmonic Maxwell studies, and the thermal-stress sequence. The numerical work itself lives in `runmat-analysis-fea`; this crate owns the hand-off between that work and the scheduler, artifact store and usage accounting.

This crate is part of RunPhysics, RunMat's simulation product. Most users want RunPhysics itself, or the `runmat` command-line tool (`runmat run study.fea`), instead. The API is internal to RunMat: it changes between releases without notice and is not stable for outside use.

## Features

- `occt-native`: enables native exact-CAD geometry evaluation through `runmat-geometry-io`'s OCCT provider.

## Part of RunPhysics

RunPhysics runs finite element and multiphysics studies on exact CAD geometry. It shares one runtime, matrix and GPU math layer, parallel and distributed execution layer, and sign-in with RunMat and CompileCAD.

- Product: https://runphysics.com
- Docs: https://runphysics.com/docs/simulation/solves
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
