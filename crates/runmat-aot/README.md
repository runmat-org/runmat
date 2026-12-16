# runmat-aot

`runmat-aot` turns compiled RunMat programs into standalone native executables. It links verified native user objects with a matching RunMat runtime archive: it validates the archive's identity, target, ABI, schema and builtin catalog, decodes the payload, discovers the system linker, writes linker response files, and publishes outputs atomically with structured diagnostics. The `runmat` CLI calls it for `runmat compile`.

This crate is part of RunMat's native compilation toolchain; most users want the `runmat` CLI instead. Its API serves the CLI and other RunMat crates and is not stable for outside use. It is host-only: browser and WebAssembly hosts use portable execution artifacts and report that native compilation is unavailable, and the crate stays out of the portable dependency graph.

## Build and acquire the compile-time runtime

`scripts/build-runmat-with-aot-runtime.sh` and its PowerShell equivalent build a light CLI plus a separate runtime pack and descriptor. The pack contains the compressed native archive, its manifest, first-party license files and third-party notices. The CLI embeds the descriptor's exact pack digest and native compatibility identity.

`runmat aot install` downloads and verifies the matching pack into the user cache. `runmat aot install --offline --from PATH` provisions an already downloaded pack through the same verifier. The first compilation can ask for consent to install; unattended callers install first or pass `--install-aot-runtime`. Running a script does not download a compile-time pack.

The crate's build script supports three configurations:

- No runtime inputs: a developer build runs ordinary code, and native compilation reports that the build lacks its distribution descriptor.
- `RUNMAT_AOT_RUNTIME_MANIFEST` alone: embeds the trusted distribution descriptor for a light CLI. The CLI acquires the pack and supplies a verified archive to the linker.
- Both `RUNMAT_AOT_RUNTIME_ARCHIVE` and `RUNMAT_AOT_RUNTIME_MANIFEST`: embeds the compressed payload and native archive manifest in the consumer.

The build rejects an archive input without its manifest. Runtime packs supply the compile-time runtime; the external linker and system-library requirements still apply.

## Selected paired products

`compile_operator_selected_pair` uses the `selected_admission` loader with a caller-issued host admission, selected-pack manifest and component root. The CLI's selected compiler uses the same loader. Selected packs require external tool qualification, source-loading capability and a storage allowance. Both linked roles receive completed-image digests. The pair is published as two separate file writes; a failure can leave one written without the other.

The `runmat-aot-pack` binary's `--selected-tree` and `--selected-pack` modes produce exact tool and sysroot metadata and runtime components from explicit build declarations. Those modes do not qualify the products or issue host admission. Building a stock compile-time runtime pack, including with `--profile dev`, does not produce a selected pack or qualify a toolchain.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs and compiles it into standalone executables.

- Product page: https://runmat.com/runtime/compile
- Docs: https://runmat.com/docs/runtime/getting-started/cli#compile
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
