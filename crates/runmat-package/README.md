# runmat-package

`runmat-package` resolves RunMat package dependencies. It defines stable package identities, interprets `runmat.toml` manifests, produces deterministic `runmat.lock` lockfiles and frozen resolved graphs, and owns solver policy, source ports, verification policy and vendor plans. The CLI, Desktop, browser/WASM host, LSP and CI all consume the graph this crate produces, so every surface runs the same dependency versions.

This crate is part of RunMat's package system; most users want `runmat package` in the `runmat` CLI instead. Its API is not stable for outside use.

```text
runmat-config ──► runmat-package ──► consumers at composition roots
                        ▲
                        │
             runmat-package-cache
                        ▲
                        │
          runmat-package-cache-native
```

`runmat-package` never depends on the cache, Core, LSP, CLI, Desktop, Server or native host adapters. It contains no CLI rendering, native filesystem, cache or database implementation, HTTP authentication, Core compilation, LSP state, Desktop state or private Server types.

All deterministic policy compiles for native and WASM targets. Source, cache, network and clock access cross explicit async ports. Native paths, virtual mount paths, browser origins, IndexedDB keys, credentials, signed URLs and authorization material are excluded from stable identities and lockfiles.

`lib.rs` re-exports the public API. Identity, lock, graph, resolution, source, verification and vendor logic each live in their own module.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs, with packages that resolve the same way on every surface.

- Product page: https://runmat.com/packages
- Docs: https://runmat.com/docs/runtime/packages
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
