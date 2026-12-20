# runmat-package-cache

`runmat-package-cache` defines how RunMat stores downloaded packages, in a form that works in native hosts and in the browser. It owns canonical cache metadata, optimistic transactions, object verification, materialization transitions, lease acquisition, renewal and release, pins, quota and corruption records, recovery and garbage-collection planning. Storage backends implement its transactional port.

This crate is part of RunMat's package system; most users want `runmat package cache` in the `runmat` CLI instead. Its API is not stable for outside use.

```text
runmat-package ──► runmat-package-cache ◄── native/browser composition roots
                              │
                   transactional backend port
                         ╱                 ╲
        runmat-package-cache-native     IndexedDB adapter
```

The crate compiles for native targets and `wasm32-unknown-unknown`. It contains no native paths, SQLite, filesystem locks, Git transport, IndexedDB, JavaScript globals, authentication, CLI rendering or Desktop state. Backends atomically compare-and-swap a complete metadata snapshot together with object byte writes and deletes. Conflicts are ordinary retryable outcomes; quota and corruption are explicit results.

## Recovery

- An atomic backend transaction is the only publication point.
- Staging state and payloads that do not form a complete verified closure are discarded.
- A missing or evicted payload is a typed cache miss.
- A digest failure is reported as corruption; the cache never falls back to unverified bytes.
- Active pins and unexpired leases are garbage-collection roots.
- Writers holding a stale revision retry from a fresh snapshot.

The same status and garbage-collection functions drive the native CLI and the browser.

## Sources

Git archives and RunMat Server project snapshots enter through source-specific inventory adapters. Both become the same validated blobs and canonical `TreeManifest` before publication. A Server source binds the normalized service origin, project ID, exact snapshot ID and tree digest. A failed transfer is never published. A previously authorized exact snapshot can be replayed from the local cache after access is later lost or the remote copy is deleted.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs, with packages that resolve the same way on every surface.

- Product page: https://runmat.com/packages
- Docs: https://runmat.com/docs/runtime/packages
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
