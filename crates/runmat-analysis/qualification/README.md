# runmat-analysis-qualification

`runmat-analysis-qualification` holds the FEA requirement register and the tools that link each requirement to the tests that witness it. The build script generates the register from the capability ledger at `docs/simulation/ledger.json` in the repository: every requirement with its acceptance statement and obligations, and the ids of the ledger's reference checks. The `witness` module scans the repository for witness tags declared at tests and validates them against the register. A valid tag shows only that a test claims to witness an obligation; the evidence report runs the tests to find out whether they pass.

RunMat developers use this crate to keep simulation documentation and test evidence in step with the code. It is part of RunPhysics, RunMat's simulation product, and has no use outside the RunMat repository. The API is internal: it changes between releases without notice and is not stable for outside use.

## Binaries

Both require the `docs-export` feature.

- `export_docs --out <file>` validates the register and writes it as versioned JSON for documentation tooling. The export marks itself discovery-only: it never records a requirement as qualified.
- `evidence_report [--out-dir DIR] [--cargo "prefix words"] [--package NAME]... [--no-run]` runs every tagged witness test through cargo, one invocation per package, and writes the evidence catalog as Markdown and JSON.

## Part of RunPhysics

RunPhysics runs finite element and multiphysics studies on exact CAD geometry. It shares one runtime, matrix and GPU math layer, parallel and distributed execution layer, and sign-in with RunMat and CompileCAD.

- Product: https://runphysics.com
- Docs: https://runphysics.com/docs/simulation/validation
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
