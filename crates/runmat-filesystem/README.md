# runmat-filesystem

`runmat-filesystem` is the file layer under every RunMat file function. Code calls `read`, `write`, `read_to_string`, `remove_file`, `atomic_replace` and the other module-level functions, and the crate sends each call to the installed `FsProvider`. Providers cover the local disk (`NativeFsProvider`), memory (`MemoryFsProvider`), a sandbox that captures I/O (`SandboxFsProvider`), a RunMat server workspace (`RemoteFsProvider`), and JavaScript host callbacks in the browser (`js` module). A host installs one with `set_provider`, swaps it temporarily with `replace_provider` or `with_provider_override`, or pins one to the current thread with `pin_thread_provider`.

Paths such as `s3://bucket/data/a.csv`, `gs://`, `wasbs://`, `hdfs://` and `runmat-server://org/project/path` name remote objects. The crate routes each one to the provider for its scheme before any local lookup, so file functions read and write remote data with the same calls they use for local files. Credentials come from the documented environment variables or a host override. Native builds use one storage client per bucket; browser builds use the services' REST APIs through server-signed URLs, SAS tokens or WebHDFS.

The crate also defines the workspace contracts that hosts share: workspace identity, transactions that publish a set of files together, pinned inputs for runs, staged outputs and exclusive file locks.

This crate is part of the RunMat runtime; most users want the `runmat` CLI or the `runmat` npm package instead. Browser hosts supply a provider through the npm package. Its API is not stable for outside use.

## Part of RunMat

RunMat runs MATLAB-syntax code on CPUs and GPUs, natively and in the browser. RunMat, CompileCAD and RunPhysics share one runtime, and file functions in all three read and write through this layer.

- Product page: https://runmat.com
- Docs: https://runmat.com/docs/runtime/fs
- Remote data: https://runmat.com/docs/runtime/fs/remote-data
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
