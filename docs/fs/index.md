# Filesystem Abstraction

`runmat-filesystem` gives the runtime one filesystem API across native CLI execution, sandboxed hosts, WASM hosts, and the remote project filesystem. Runtime code calls the same provider-neutral functions for `load`, `save`, `fopen`, `dir`, `which`, plotting exports, replay artifacts, datasets, and source loading.

The provider boundary is deliberately below MATLAB builtins. Builtins should not know whether a path resolves to local disk, a browser-provided filesystem, a sandbox root, or a remote object store behind RunMat Server.

## Pages

- [Datasets API](/docs/runtime/fs/datasets)

## Architecture

```mermaid
flowchart TD
  Builtins["runtime builtins<br/>load, save, fopen, dir, which, print"]
  Core["session source loading<br/>SourceInput::Path"]
  Replay["plot replay and data artifacts"]
  API["runmat-filesystem API<br/>read_async, OpenOptions, metadata_async"]
  Provider["FsProvider trait"]
  Native["NativeFsProvider<br/>std::fs"]
  Sandbox["SandboxFsProvider<br/>rooted local filesystem"]
  Wasm["JsFsProvider<br/>host JavaScript callbacks"]
  Remote["RemoteFsProvider<br/>RunMat Server + object storage"]

  Builtins --> API
  Core --> API
  Replay --> API
  API --> Provider
  Provider --> Native
  Provider --> Sandbox
  Provider --> Wasm
  Provider --> Remote
```

```text
           ┌────────────────────┐
           │ RunMat Runtime     │
           │ (wasm/native)      │
           ├────────────────────┤
           │ Virtual FS (VFS)   │  <-- filesystem abstraction
           │  • open/read/write │
           │  • metadata        │
           │  • directory ops   │
           └────────┬───────────┘
                    │
        ┌───────────┴─────────────────────────────────────────────────────┐
        │                Backends                                         │
        │                                                                 │
   ┌────┴────┐   ┌────────────┐   ┌─────────────┐   ┌─────────────────┐   │
   │ Native  │   │ Browser    │   │ Desktop     │   │ Remote          │   │
   │ Std FS  │   │ Storage    │   │ Host Proxy  │   │ Gateway         │   │
   └─────────┘   └────────────┘   └─────────────┘   └─────────────────┘   │
   - std::fs      - IndexedDB       - Native shell    - Signed URL fetch  │
   - mmap         - OPFS            - Native FS       - Chunked streaming │
   - async disk   - In-memory       - Cache layer     - Cred mgmt         │
        │                │                 │                 │            │
        └────────────────┴─────────────────┴─────────────────┴────────────┘
```

The active provider is stored as a global `Arc<dyn FsProvider>` behind a lock. `set_provider` installs a provider for the process, while `replace_provider` and `with_provider_override` install scoped providers for tests or host-specific execution. On WASM, relative paths are resolved against a runtime-managed current directory; on native targets, current-directory behavior delegates to `std::env`.

## Provider Contract

`FsProvider` covers file handles, whole-file operations, metadata, directory traversal, path normalization, mutation, and dataset chunk endpoints.

| Operation group | Methods |
| --- | --- |
| File handles | `open`, `open_async`, `FileHandle::{Read, Write, Seek, flush_async, sync_all_async}` |
| Whole-file I/O | `read`, `write`, `remove_file` |
| Metadata | `metadata`, `symlink_metadata`, `canonicalize` |
| Directories | `read_dir`, `create_dir`, `create_dir_all`, `remove_dir`, `remove_dir_all`, `rename` |
| Permissions | `set_readonly` |
| Batched reads | `read_many` |
| Dataset objects | `data_manifest_descriptor`, `data_chunk_upload_targets`, `data_upload_chunk` |

`OpenOptions` mirrors the standard read/write/append/truncate/create/create-new flags. `File` wraps the provider-specific `FileHandle` and exposes normal `Read`, `Write`, and `Seek`, plus async flush and sync entrypoints.

The default `read_many` implementation is sequential and tolerant of misses: each path returns a `ReadManyEntry` with bytes or an error string. WASM hosts can override `readMany` to batch requests in JavaScript.

## Providers

| Provider | Target | Role |
| --- | --- | --- |
| `NativeFsProvider` | Native | Direct `std::fs` wrapper for local CLI and test execution. |
| `SandboxFsProvider` | Native | Resolves every incoming path under a fixed root and virtualizes returned paths back to sandbox paths. |
| `PlaceholderFsProvider` | WASM default | Fails with `Unsupported` until a host installs a real provider. |
| `JsFsProvider` | WASM host integration | Installed by `runmat-wasm`; delegates file calls to JavaScript callbacks such as `readFile`, `writeFile`, `metadata`, `readDir`, and optional `readMany`. |
| `RemoteFsProvider` | Native and WASM variants | Talks to RunMat Server filesystem endpoints and signed object-store URLs. |

The sandbox provider is used when a host wants local `std::fs` behavior without giving MATLAB code access to arbitrary host paths. It normalizes `..` and absolute paths under the configured root, creates parent directories for writes, and returns virtualized paths from directory listings and canonicalization.

## Builtin Integration

Most filesystem behavior exposed to MATLAB code lives in runtime builtins, but those builtins use the provider API instead of `std::fs`.

| Builtin family | Filesystem dependency |
| --- | --- |
| Text and binary file I/O | `fopen`, `fread`, `fwrite`, `fprintf`, `fclose`, `feof`, `frewind`, `fileread`, `filewrite` use `OpenOptions` and `File`. |
| MAT files | `load` and `save` open provider-backed files, so MAT I/O works against local, sandboxed, WASM, or remote storage. |
| Tabular I/O | `csvread`, `csvwrite`, `dlmread`, `dlmwrite`, `readmatrix`, and `writematrix` use provider-backed handles and metadata checks. |
| REPL filesystem commands | `cd`, `pwd`, `dir`, `ls`, `mkdir`, `rmdir`, `delete`, `copyfile`, `movefile`, `addpath`, `rmpath`, `genpath`, `savepath`, `tempname` use provider metadata, directory, rename, removal, and current-directory APIs. |
| Introspection | `exist` and `which` combine workspace lookup, builtin metadata, class lookup, and provider-backed path search. |
| Images and plotting | `imread`, `imshow`, and `print` read or write through the provider; `print` writes to a temporary path and renames into place. |
| Datasets and replay | Runtime dataset APIs and plotting replay use provider reads, writes, batched reads, manifests, and chunk upload targets. |
| Source loading | `ExecutionRequest` with `SourceInput::Path` reads the script through `read_to_string_async`. |

`exist` and `which` are worth calling out because they are not simple metadata checks. They first consider workspace variables and registered builtins, then use path-search helpers to check files, folders, class folders, classdef files, MEX/P-code/Simulink/library extensions, and canonical paths through the provider.

## Remote Filesystem

`RemoteFsProvider` maps provider calls onto RunMat Server project endpoints. Metadata and directory operations go through JSON API routes, while large file payloads are moved through chunked server reads or signed object-store URLs.

```mermaid
flowchart TD
  Caller["builtin or CLI command"]
  Provider["RemoteFsProvider"]
  Meta["GET /fs/metadata"]
  SmallRead["GET /fs/read<br/>offset + length"]
  DownloadUrl["GET /fs/download-url"]
  Range["signed URL range GET"]
  SmallWrite["PUT /fs/write<br/>offset chunks"]
  SessionStart["POST /fs/upload-session/start"]
  Targets["POST /fs/upload-session/chunks"]
  PutTargets["parallel PUT upload targets"]
  Complete["POST /fs/upload-session/complete"]
  Shards["/.runmat/shards/*<br/>manifest indirection"]

  Caller --> Provider
  Provider --> Meta
  Provider --> SmallRead
  Provider --> DownloadUrl --> Range
  Provider --> SmallWrite
  Provider --> SessionStart --> Targets --> PutTargets --> Complete
  Provider --> Shards
```

Remote configuration controls transport behavior:

| Config field | Default | Meaning |
| --- | --- | --- |
| `chunk_bytes` | 16 MB | Unit of ranged reads and chunked writes. |
| `parallel_requests` | 4 | Number of worker threads used for native remote chunk transfers. |
| `direct_read_threshold_bytes` | 64 MB | Files at or above this size use a signed download URL and ranged reads. |
| `direct_write_threshold_bytes` | 64 MB | Files at or above this size use upload-session or multipart upload flow. |
| `shard_threshold_bytes` | 4 GB | Files at or above this size are written as shard objects plus a manifest. |
| `shard_size_bytes` | 512 MB | Target size for each shard. |
| `retry_max_attempts` | 5 | Retries transient HTTP failures. |

Transient `429`, `500`, `502`, `503`, and `504` responses are retried with capped exponential backoff.

## Parallel Remote Reads

Native remote reads are designed to keep the network busy. After metadata determines file length, the provider splits the file into `chunk_bytes` tasks. A scoped worker pool with up to `parallel_requests` threads drains a shared queue. Each worker downloads a chunk either from `/fs/read` or from a signed URL range request. Chunks are stored by index and copied into the final buffer at their byte offsets after all workers finish.

For large reads, `direct_read_threshold_bytes` switches the path to a single signed download URL. The provider still splits that object into range requests and fetches those ranges in parallel. This avoids routing the payload through the API server while still saturating available client-to-object-store bandwidth.

Sharded files are represented by a small manifest whose hash is `manifest:v1`. The provider reads the manifest, downloads each shard, and concatenates shard payloads in manifest order. Each shard is itself read through the same raw-file path, so large shard downloads still use chunk/range parallelism.

## Parallel Remote Writes

Small unsharded writes use `/fs/write` with offsets and `final=true` on the last chunk. That path is sequential because it writes through the gateway.

Larger writes use upload sessions. The provider computes a full-file SHA-256, asks the server to start an upload session, describes every chunk with offset, size, and chunk hash, receives upload targets, then runs `parallel_requests` worker threads that PUT chunk slices directly to those targets. After all workers finish, it completes the session with the expected size, hash, and chunk count.

If the newer upload-session endpoint is unavailable, the provider falls back to a legacy multipart flow: create multipart upload, presign each part, upload parts in parallel, collect ETags, sort parts by part number, and complete multipart upload.

Very large writes use sharding before the upload-session decision. The provider writes each shard under `/.runmat/shards/<uuid>`, then writes a manifest to the requested path. This keeps individual object writes bounded while preserving a single logical file at the provider API.

## Dataset Chunk Contract

Dataset APIs use provider-neutral data-contract types instead of normal file paths:

| Type | Purpose |
| --- | --- |
| `DataManifestRequest` | Fetches dataset manifest metadata for a path and optional version. |
| `DataManifestDescriptor` | Returns schema version, format, dataset ID, update timestamp, and transaction sequence. |
| `DataChunkUploadRequest` | Requests upload targets for an array's chunk objects. |
| `DataChunkUploadTarget` | Describes the method, URL, headers, and key for uploading one chunk. |

Native providers map these to local manifest and chunk files. Remote providers map them to `/data/manifest`, `/data/chunks/upload-targets`, and direct chunk upload URLs. Runtime dataset builtins can therefore use the same code path for local, sandboxed, and remote datasets.

## Remote Locations in the Browser

File functions take `s3://`, `gs://`, `wasbs://`, `hdfs://`, `runmat-server://` and `http(s)://` locations in the browser as well as natively. In the browser the run's worker sends synchronous requests straight to the storage service. The browser and native backends share one set of folder and file rules (a folder is a key prefix with an optional `key/` marker object, a file rename copies and deletes, pinned reads check the recorded version); only the transport differs.

| Scheme | How requests are authorized | Host settings |
|---|---|---|
| `s3://`, `gs://` | The RunMat server signs each request with the storage connection that the project's organization keeps for the bucket (`POST /v1/storage/sign`). The page never holds the key. | `initRunMat({ remoteLocations: { serverUrl, token, projectId } })` |
| `wasbs://`, `wasb://` | A shared access signature (SAS) token is appended to every request. | `remoteLocations.azureSasToken`, or `AZURE_STORAGE_SAS_TOKEN`; `AZURE_STORAGE_BLOB_ENDPOINT` for an emulator or custom domain |
| `hdfs://` | The name node's WebHDFS REST API (`/webhdfs/v1`); data moves to and from the data node the name node names. Clusters with simple authentication take the user name. | `remoteLocations.webhdfsUrl` (or `RUNMAT_WEBHDFS_URL`); without it, `hdfs://host/path` uses `http://host:9870`, and `hdfs:///path` is refused. `remoteLocations.hadoopUserName` (or `HADOOP_USER_NAME`) |
| `runmat-server://` | The signed-in session token. | `remoteLocations: { serverUrl, token }` |
| `http://`, `https://` (other hosts) | None: internet files are read anonymously and are read only. Writes and deletes fail with "read only"; folders cannot be listed, so wildcards do not apply. | None |

`https://` object URLs of S3 and Azure Blob storage are the same locations as their scheme form, natively and in the browser, and use that scheme's settings:

| URL | Same location as |
|---|---|
| `https://bucket.s3.region.amazonaws.com/key`, `https://bucket.s3.amazonaws.com/key`, `https://bucket.s3-region.amazonaws.com/key` (virtual-host style) | `s3://bucket/key` |
| `https://s3.region.amazonaws.com/bucket/key`, `https://s3.amazonaws.com/bucket/key` (path style) | `s3://bucket/key` |
| `https://account.blob.core.windows.net/container/key` (and other `*.blob.core.*` clouds) | `wasbs://container@account.blob.core.windows.net/key` (`http://` maps to `wasb://`) |

Natively, the region in an S3 URL's host applies when `AWS_DEFAULT_REGION` and `AWS_REGION` are unset. Messages name the location in its scheme form. URLs with a query string (for example a presigned URL) are refused.

An organization admin adds a storage connection in Settings → Organization → Storage (Add bucket), or with `PUT /v1/orgs/{org_id}/storage-connections/{s3|gs}/{bucket}`: the endpoint (omit it for the provider's public endpoint), the region, `read_only` or `read_write` access, and an access key (an S3 access key, or a Cloud Storage HMAC key). The server seals the secret with its credential encryption key and never returns it. Members of the project's organization can then ask for signed URLs, which last 300 seconds by default and 900 at most. The server refuses writes through a read-only connection (403), buckets without a connection (404), and callers outside the organization.

Each bucket, container, HDFS cluster or web server must allow the page's origin (CORS). On HDFS, set `hadoop.http.cross-origin.enabled` (with `hadoop.http.filter.initializers` naming `org.apache.hadoop.security.HttpCrossOriginFilterInitializer`) on the name node and the data nodes, allowing `GET`, `PUT` and `DELETE`. A web server that serves internet files allows `GET`, `HEAD` and the `Range` header. Without the rule, the browser blocks every request and the file function reports a network or CORS failure.

| Rule | Value |
|---|---|
| Allowed origins | The app's origin |
| Allowed methods | `GET`, `HEAD`, `PUT`, `DELETE` (Azure also `OPTIONS`) |
| Allowed headers | `Range`, `If-Match`, `If-None-Match`, `Content-Type`; Azure also `x-ms-*` |
| Exposed headers | `ETag`, `Content-Length`, `Content-Range`, `Last-Modified`; S3 also `x-amz-version-id`, Azure also `x-ms-*` |

`ETag` must be exposed for pinned reads: a run pins each remote input to its ETag, and reads send it as `If-Match`, so an object that changes during the run fails the read. HDFS files and internet files without an exposed `ETag` are pinned to their modification time and length (`Last-Modified` on the web), checked before and after each read.

Parquet works in the browser as natively: `parquetread`, `parquetwrite`, `parquetinfo` and `parquetDatastore` (with `tall`) on local files and on every location above. The browser build reads and writes the Snappy, Gzip, Brotli, Zstandard and uncompressed codecs, and also reads LZ4 (raw and frame) files. `readall(ds, UseParallel=true)` needs local Parquet workers, which the browser does not have; it fails with `RunMat:readall:ParallelUnavailable`.

A SAS token in the page is a bearer credential. Scope it to one container and give it an expiry.

## Boundaries

The filesystem crate does not parse MATLAB file formats and does not implement MATLAB path semantics by itself. MAT parsing, CSV formatting, path search, class lookup, and REPL command behavior live in runtime builtins. The filesystem layer only provides consistent storage operations and enough provider-specific extension points for fast remote data movement.

## Read next

- [Datasets API](/docs/runtime/fs/datasets)
- [Language Server Protocol (LSP)](/docs/runtime/lsp)
