# runmat-geometry-kernel

`runmat-geometry-kernel` defines the contract between CompileCAD's design layer and a geometry engine. A kernel takes one canonical operation (`KernelOp`: SI values, frames in part coordinates, sketch curves by authored id) over bodies it made, and returns its output bodies, a topology summary for each and one `OpHistory` record that names the sources of every output face and body and lists the deleted ones. A kernel that cannot report complete history fails with `KernelError::HistoryIncomplete`. The crate also defines the `Tessellator`, `GeometryAnalyzer` and `ExactQueries` traits for display meshes, analysis and exact queries.

No kernel type crosses these traits. `runmat-cad` re-exports the contract and implements it with a grid test kernel; `runmat-geometry-io` implements it on OCCT's exact B-rep (feature `occt-kernel`). The crate depends only on `serde` and `thiserror`.

This crate is part of RunMat's CAD layer; most users want CompileCAD instead. Its API changes between releases and is not stable for outside use.

## Part of CompileCAD

CompileCAD models parts, assemblies and drawings as text files and regenerates them through this contract.

- Product: https://compilecad.com
- Docs: https://compilecad.com/docs/mcad/part/features
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
