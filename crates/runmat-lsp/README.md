# runmat-lsp

`runmat-lsp` is the RunMat language server. It speaks the Language Server Protocol for MATLAB-syntax `.m` files, `.fea` simulation studies, and `.part`, `.assembly`, `.drawing`, `.circuit` and `.circuit.layout` design files. It provides diagnostics, hover with builtin documentation, completion, signature help, go to definition, references, rename, semantic highlighting, formatting, code actions, and document and workspace symbols. The `runmat-lsp` binary serves LSP over stdin and stdout for any editor with an LSP client; the `wasm` feature builds the same server for the browser.

```bash
cargo install runmat-lsp
```

The default `native` feature includes OpenCascade (OCCT) geometry for design files, so the build needs CMake as described in the [build guide](https://runmat.com/docs/runtime/development/build-system).

This crate is part of RunMat's editor tooling. Use the binary; the Rust library API serves RunMat Desktop and the browser build and is not stable for outside use.

## Builtin documentation

The build script calls `runmat_builtins::documentation_export::export_canonical_presentation()` and writes one aggregate, `builtin_documentation.json`, into `OUT_DIR`. The canonical builtin catalog is the only source: the build reads no files outside the package, and LSP consumers do not enumerate, include, or merge individual JSON sidecars. Hovers keep the catalog's prose, sections, examples and FAQs.

The presentation envelope is explicitly labeled `editor_prose` with `executable_qualification: false`. It retains complete exported rows, including fixture and verification metadata, but does not qualify executable examples. Ownership, identity and link checks still apply, so duplicate owners, duplicate identities or slugs, and unresolved links fail the build. The strict documentation CLI keeps its own validation and schema, and presentation envelopes cannot serve as documentation-cutover evidence.

## Part of RunMat

The same server backs code editing in RunMat Desktop and the browser, including CompileCAD design files and RunPhysics studies.

- Product: https://runmat.com
- Docs: https://runmat.com/docs/runtime/lsp
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 with the RunMat Free Use grant. Each version converts to the Apache License 2.0 three years after it is first published. See https://runmat.com/license.
