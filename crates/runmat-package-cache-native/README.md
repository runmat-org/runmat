# runmat-package-cache-native

`runmat-package-cache-native` stores RunMat packages on disk for native hosts such as the `runmat` CLI. It implements the portable `runmat-package-cache` policy with SQLite for atomic cache publication, private staging directories, read-only promoted package trees, process locks, Git transport, and registry and RunMat Server sources.

This crate is part of RunMat's package system; most users want `runmat package` in the `runmat` CLI instead. Its API is not stable for outside use.

```text
portable transactions ──► SQLite state + payloads
portable mount plan  ──► private staging ──► immutable tree
native coordination ──► narrow process lock
```

SQLite owns atomic cache publication and compare-and-swap serialization. Filesystem modules own platform paths, private staging, atomic promotion and read-only mounts. Git transport and archive policy are separate modules; this crate does not solve dependencies or own package graph policy.

## Cache location and behavior

The default root is `runmat/packages` under the platform cache directory. Hermetic hosts and CI can set `RUNMAT_PACKAGE_CACHE_DIR`.

Exact Git snapshots are published to SQLite with their verified blobs before materialization, so a locked snapshot can replay offline even when the bare Git database is unavailable. Concurrent processes use renewable session leases plus repository- and tree-scoped locks, verify an existing materialization before reusing it, expose only read-only promoted trees, and remove an unreferenced physical tree only after a lock-protected check of fresh state.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs, with packages that resolve the same way on every surface.

- Product page: https://runmat.com/packages
- Docs: https://runmat.com/docs/runtime/packages
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
