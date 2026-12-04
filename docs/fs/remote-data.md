# Read and Write Remote Data

RunMat file functions accept a remote location wherever they accept a file or folder name. Write the location as a URL, for example `s3://bucket/data/input.csv`, and call `readmatrix`, `writetable`, `fopen`, `dir`, `isfile`, `copyfile` or another file function as you would for a local file.

```matlab
M = readmatrix("s3://lab-data/runs/2026-11/pressure.csv");
writematrix(M * 2, "s3://lab-data/results/pressure-scaled.csv");
```

This page covers the location formats, credentials natively and in the browser, large files, datasets on remote storage, and RunMat cloud projects.

## Location formats

| Scheme | Location | Storage |
| --- | --- | --- |
| `s3://` | `s3://bucket/path/file.csv` | S3 API object storage, including S3-compatible services through a custom endpoint |
| `gs://` | `gs://bucket/path/file.csv` | Cloud Storage buckets |
| `wasbs://`, `wasb://` | `wasbs://container@account.blob.core.windows.net/path/file.csv` | Azure Blob storage (`wasbs://` uses HTTPS, `wasb://` uses HTTP) |
| `hdfs://` | `hdfs://namenode:8020/path/file.csv`, or `hdfs:///path/file.csv` for the default name node | HDFS clusters |
| `runmat-server://` | `runmat-server://org/project/path/file.csv` | A file in a RunMat cloud project; `org` and `project` are slugs or IDs |
| `http://`, `https://` | `https://example.org/data/file.csv` | Files served by a web server, read only |

In `wasbs://container@account/...`, an account without a dot expands to `account.blob.core.windows.net`.

S3 and Azure Blob object URLs name the same objects as their scheme form and use that scheme's credentials:

| URL | Same location as |
| --- | --- |
| `https://bucket.s3.region.amazonaws.com/key`, `https://bucket.s3.amazonaws.com/key`, `https://bucket.s3-region.amazonaws.com/key` | `s3://bucket/key` |
| `https://s3.region.amazonaws.com/bucket/key`, `https://s3.amazonaws.com/bucket/key` | `s3://bucket/key` |
| `https://account.blob.core.windows.net/container/key` (and other `*.blob.core.*` hosts) | `wasbs://container@account.blob.core.windows.net/key` (`http://` maps to `wasb://`) |

Rules that apply to every scheme:

- A remote location is always absolute. RunMat never joins it to the current folder.
- `.` and `..` segments are resolved; `..` cannot leave the bucket, container or project root.
- Locations that contain `?`, `#` or `\` are refused. A presigned URL, which carries its signature in a query string, therefore cannot be used as a location.
- On object storage, a folder is a key prefix. `mkdir` writes an empty `folder/` marker object, and `dir` lists the keys below the prefix.
- Error messages name the location in its scheme form, so an S3 object URL appears as `s3://bucket/key`.

## Examples by scheme

Read and write cloud object storage:

```matlab
% s3://
T = readtable("s3://lab-data/survey/2026.csv");
writetable(T, "s3://lab-data/survey/2026-clean.csv");

% gs://
img = imread("gs://imaging-raw/plates/plate-014.png");

% wasbs://
P = parquetread("wasbs://telemetry@labstore.blob.core.windows.net/flights/f101.parquet");
```

List, test and copy remote files:

```matlab
listing = dir("s3://lab-data/survey/*.csv");
{listing.name}

if isfile("s3://lab-data/survey/2026.csv")
    copyfile("s3://lab-data/survey/2026.csv", "local-copy.csv");
end
```

Read and write HDFS:

```matlab
M = readmatrix("hdfs://namenode:8020/projects/wind/speeds.csv");
writematrix(M, "hdfs://namenode:8020/projects/wind/speeds-copy.csv");
```

Read a file from a RunMat cloud project:

```matlab
txt = fileread("runmat-server://acme/wind-study/notes/setup.txt");
```

Read a file from a web server:

```matlab
M = readmatrix("https://example.org/data/calibration.csv");
```

Web locations are read only. Writes and deletes fail with an error that says internet locations are read only. A web server cannot list a folder, so `dir` and wildcards do not apply to `http://` and `https://` locations; name each file.

`parquetDatastore` and `tall` read remote Parquet files in a run that pins its inputs. In a cloud project, list the files under Settings → Project → Remote inputs (see [Runs in a cloud project](#runs-in-a-cloud-project)), then read them. Wildcards match within one folder level, as they do for local paths:

```matlab
ds = parquetDatastore("s3://lab-data/flights/*.parquet");
t = tall(ds);
```

## Credentials and settings natively

Natively (the CLI and the Desktop app), RunMat reads credentials and settings from environment variables. A run can also set them with `setenv`; the file calls after `setenv` use the new value. Settings are read on every call, so a changed variable takes effect on the next file call.

| Scheme | Variables |
| --- | --- |
| `s3://` | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`; region from `AWS_DEFAULT_REGION` or `AWS_REGION`; endpoint from `AWS_ENDPOINT_URL_S3` or `AWS_ENDPOINT_URL` |
| `gs://` | `GOOGLE_APPLICATION_CREDENTIALS` (path to a service account key file); `STORAGE_EMULATOR_HOST` for an emulator |
| `wasbs://`, `wasb://` | One of `MW_WASB_SAS_TOKEN` or `AZURE_STORAGE_SAS_TOKEN` (SAS token), `MW_WASB_SECRET_KEY` or `AZURE_STORAGE_KEY` (account key), `AZURE_STORAGE_CONNECTION_STRING`; `AZURE_STORAGE_BLOB_ENDPOINT` for an emulator or custom domain |
| `hdfs://` | For `hdfs:///path`, the name node comes from `fs.defaultFS` in `core-site.xml`, found under `HADOOP_CONF_DIR`, or under `etc/hadoop` or `conf` in `MATLAB_HADOOP_INSTALL`, `HADOOP_PREFIX` or `HADOOP_HOME` |
| `runmat-server://` | `RUNMAT_API_KEY` (API token); `RUNMAT_SERVER_URL` (default `https://api.runmat.com`) |
| `http://`, `https://` | None |

Credential rules:

- Without credentials, RunMat reads `s3://`, `gs://` and `wasbs://` anonymously. This works for public buckets and containers.
- `s3://` uses region `us-east-1` when no region variable is set and the location is not an object URL that names a region. A region in an S3 object URL's host applies when `AWS_DEFAULT_REGION` and `AWS_REGION` are unset.
- RunMat reads only the variables in the table. It does not read shared credential or configuration files from the storage providers' command line tools, and it does not query cloud instance metadata services.
- When several Azure credentials are set, a SAS token takes precedence over an account key.
- For `runmat-server://` in a script, the CLI uses `RUNMAT_API_KEY`. The token stored by `runmat login` is used by the `runmat fs`, `runmat project` and `runmat remote` commands.

Set credentials in a script:

```matlab
setenv("AWS_ACCESS_KEY_ID", getenv("LAB_S3_KEY_ID"));
setenv("AWS_SECRET_ACCESS_KEY", getenv("LAB_S3_SECRET"));
setenv("AWS_DEFAULT_REGION", "eu-west-1");
M = readmatrix("s3://lab-data/runs/pressure.csv");
```

Point `s3://` at an S3-compatible service:

```bash
export AWS_ENDPOINT_URL_S3=https://objects.example.internal
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
runmat run analysis.m
```

To turn remote locations off for a host, set `RUNMAT_REMOTE_LOCATIONS` to `0`, `off` or `false`. Every remote location then fails with "remote locations are turned off on this host".

## Credentials in the browser

In the RunMat web app and in pages that embed RunMat, the run's worker sends requests from the browser straight to the storage service. Each scheme is authorized differently:

| Scheme | Authorization in the browser |
| --- | --- |
| `s3://`, `gs://` | The RunMat server signs each request with the storage connection that the project's organization keeps for the bucket. The page never holds the storage key. An organization admin adds the connection; see [Storage connections](/docs/administration/storage). |
| `wasbs://`, `wasb://` | A shared access signature (SAS) token, appended to every request. |
| `hdfs://` | The name node's WebHDFS REST API. Clusters with simple authentication take a user name. |
| `runmat-server://` | The signed-in session token. |
| `http://`, `https://` | None; files are read anonymously. |

In the web app, `s3://`, `gs://` and `runmat-server://` use the open project and your session. For `wasbs://`, set `AZURE_STORAGE_SAS_TOKEN` (or `MW_WASB_SAS_TOKEN`) with `setenv` in the run. Scope the token to one container and give it an expiry: a SAS token in a page is a bearer credential.

`hdfs://host/path` in the browser uses WebHDFS at `http://host:9870`; the port in the location is not used. Set `RUNMAT_WEBHDFS_URL` to use another WebHDFS address, and `HADOOP_USER_NAME` for the user name. `hdfs:///path` is refused in the browser, because the browser cannot read the Hadoop configuration that names the default name node.

A page that embeds RunMat passes these settings to `initRunMat`:

```ts
import { initRunMat } from "runmat";

const session = await initRunMat({
  remoteLocations: {
    serverUrl: "https://api.runmat.com",
    token: sessionToken,      // signed-in RunMat session token
    projectId: projectId,     // project whose organization signs s3:// and gs://
    azureSasToken: undefined, // optional SAS token for wasbs://
    webhdfsUrl: undefined,    // optional WebHDFS address for hdfs://
    hadoopUserName: undefined // optional HDFS user name
  }
});
```

Call `session.setRemoteLocations(...)` with the same fields when the project or token changes, or with `null` to clear them. The fields set `RUNMAT_SERVER_URL`, `RUNMAT_API_KEY`, `RUNMAT_STORAGE_PROJECT`, `AZURE_STORAGE_SAS_TOKEN`, `RUNMAT_WEBHDFS_URL` and `HADOOP_USER_NAME`, and take precedence over values set with `setenv`.

### Allow the page's origin (CORS)

The browser sends requests to the bucket, container, cluster or web server from the page's origin. Each one must allow that origin with a CORS rule. Without the rule, the browser blocks every request and the file function reports a network or CORS failure.

| Rule | Value |
| --- | --- |
| Allowed origins | The app's origin |
| Allowed methods | `GET`, `HEAD`, `PUT`, `DELETE` (Azure also `OPTIONS`) |
| Allowed headers | `Range`, `If-Match`, `If-None-Match`, `Content-Type`; Azure also `x-ms-*` |
| Exposed headers | `ETag`, `Content-Length`, `Content-Range`, `Last-Modified`; S3 also `x-amz-version-id`, Azure also `x-ms-*` |

On HDFS, set `hadoop.http.cross-origin.enabled` on the name node and the data nodes, with `hadoop.http.filter.initializers` naming `org.apache.hadoop.security.HttpCrossOriginFilterInitializer`, and allow `GET`, `PUT` and `DELETE`. A web server that serves files allows `GET`, `HEAD` and the `Range` header.

Expose `ETag`. Pinned reads (see [Runs in a cloud project](#runs-in-a-cloud-project)) send it back as `If-Match`.

### Browser limits

- `readall(ds, UseParallel=true)` needs local Parquet workers, which the browser does not have. It fails with `RunMat:readall:ParallelUnavailable`.
- WebHDFS supports simple authentication only.

`parquetread`, `parquetwrite`, `parquetinfo` and `parquetDatastore` work in the browser on local files and on remote locations. The browser build reads and writes Snappy, Gzip, Brotli, Zstandard and uncompressed files, and also reads LZ4 (raw and frame) files.

## Runs in a cloud project

A run in a shared cloud project reads only the remote files listed under Settings → Project → Remote inputs. These listed files are also how `parquetDatastore` and `tall` reach remote Parquet files. Add a file, a folder (every file below it), or a pattern with `*` and `?` (matching within one folder level). "List files" shows what the next run will read.

Each run pins the version of every listed file: its ETag, or for HDFS files and web files without an exposed `ETag`, its modification time and length. A file that changes during the run fails the read with "'*location*' changed after this run pinned it; run again to read the new version". A remote location that is not listed fails with "this run's filesystem is restricted to its selected files".

In the Desktop app, Remote inputs are kept per computer and read with that computer's credentials. In the web app, they are kept in the browser, and `hdfs:///path` locations (the default name node) cannot be added; write the host as `hdfs://host/path`. Runs in local projects read remote locations directly, without pinning.

## Large files

How RunMat moves a large file depends on the storage:

- **Object storage and HDFS** (`s3://`, `gs://`, `wasbs://`, `hdfs://`), natively. A whole-file read, such as `readmatrix`, downloads the object in one request. A file handle opened with `fopen` reads the byte ranges it needs. A write collects the file's bytes in memory and publishes them with one upload when the write finishes, so a failed write leaves the previous object in place. Uploads larger than 8 MiB go as a multipart upload of 8 MiB parts, except on `gs://`, which uploads in one request.
- **RunMat cloud projects** (`runmat-server://`, `runmat fs`, `runmat remote run`). Natively, RunMat splits a read into 16 MiB ranged requests and fetches them with 4 parallel requests. Files of 64 MiB or more are downloaded from a signed download URL, still in parallel ranges, so the data does not pass through the API server. Writes of 64 MiB or more go straight to storage as parallel chunk uploads. Files of 4 GiB or more are stored as 512 MiB shards behind a small manifest and read back as one file. Transient HTTP failures (`429`, `500`, `502`, `503`, `504`) are retried, up to 5 attempts in all, with capped exponential backoff.

The CLI reads two settings for cloud-project transfers:

| Variable | Default | Effect |
| --- | --- | --- |
| `RUNMAT_FS_SHARD_THRESHOLD_BYTES` | 4 GiB (4294967296) | Files at or above this size are written as shards. |
| `RUNMAT_FS_SHARD_SIZE_BYTES` | 512 MiB (536870912) | Size of each shard. |

The chunk size, the number of parallel requests and the direct-transfer thresholds are fixed in the CLI. Programs that embed the Rust filesystem crate set them in `RemoteFsConfig`; see [Filesystem Abstraction](/docs/runtime/fs#remote-filesystem).

## Datasets on remote storage

A [dataset](/docs/runtime/fs/datasets) is a folder of chunk files plus a manifest, so it can live at any location that supports folders and writes:

```matlab
schema.arrays.samples = struct("dtype", "f64", "shape", [1000000 64], "chunk", [4096 64]);
ds = data.create("s3://lab-data/training/samples.data", schema);
samples = Dataset.array(ds, "samples");

DataArray.write(samples, {[1 4096], ":"}, rand(4096, 64));
X = DataArray.read(samples, {[1 4096], ":"});
```

- **Cloud projects** (`runmat-server://`, or a run inside a cloud project) are the tested remote store for datasets. A slice write uploads only the chunks it touches, through upload targets that the server issues.
- **Object storage** (`s3://`, `gs://`, `wasbs://`): datasets use ordinary object reads and writes, one object per chunk. A slice write rewrites only the chunk objects it touches (plus the chunk index and manifest), and a slice read fetches the chunk index and only the chunk objects it covers, so pick a chunk shape that matches your reads and writes (see [Choosing Chunks](/docs/runtime/fs/datasets#choosing-chunks)).
- `data.move` fails on object storage, because object storage cannot rename a folder. Use `data.copy` and then `data.delete`.
- A commit checks the manifest version before writing, but the check and the write are separate steps. Two writers that commit the same dataset at the same moment can lose one commit, on object storage and on local disk alike. Give each dataset one writer at a time.

## Cloud projects from the command line

A RunMat cloud project keeps its files on the RunMat server, with file history, snapshots and a retention policy. Sign in, pick a project, then use the project's files:

```bash
runmat login
runmat project list
runmat project select PROJECT_ID

runmat fs ls /data
runmat fs write /data/input.csv ./input.csv
runmat fs read /data/input.csv --output input.csv
runmat remote run /scripts/analysis.m
```

`runmat remote run` reads the script from the project and runs it on this computer with the project as its filesystem, so the script's relative paths resolve inside the project.

Track and restore versions:

| Task | Command |
| --- | --- |
| List a file's versions | `runmat fs history /data/input.csv` |
| Restore a file version | `runmat fs restore VERSION_ID` |
| Delete a file version | `runmat fs history-delete VERSION_ID` |
| Save a snapshot of the whole project | `runmat fs snapshot-create --message "before calibration" --tag v1` |
| List snapshots | `runmat fs snapshot-list` |
| Restore a snapshot | `runmat fs snapshot-restore SNAPSHOT_ID` |
| Tag a snapshot | `runmat fs snapshot-tag-set SNAPSHOT_ID TAG` |
| Show or set how many versions to keep | `runmat project retention get`, `runmat project retention set 20` (`0` keeps all) |
| Show a sharded file's manifest versions | `runmat fs manifest-history /data/big.bin` |

Sync a project with a git repository:

| Task | Command |
| --- | --- |
| Clone the project's snapshots into a new git repository | `runmat fs git-clone ./wind-study` |
| Pull new snapshots into the repository | `runmat fs git-pull ./wind-study` |
| Push the repository's history to the project as snapshots | `runmat fs git-push ./wind-study` |

Every `runmat fs` command takes `--project PROJECT_ID` to work on a project other than the selected one. `runmat project fs` is the same command tree. See [Remote Projects](/docs/runtime/getting-started/cli#remote-projects) in the CLI reference for sign-in options and environment variables.

## Errors

| Message contains | Cause and fix |
| --- | --- |
| `invalid remote location` | The location is malformed: a missing bucket, a missing `container@account` for `wasbs://`, or a `?`, `#` or `\`. |
| `internet locations are read only` | A write, delete or rename on an `http(s)://` location. Write to a storage scheme instead. |
| `internet locations cannot be listed` | `dir` or a wildcard on an `http(s)://` location. Name each file. |
| `names the default HDFS name node` | `hdfs:///path` without a Hadoop configuration that sets `fs.defaultFS`. Set `HADOOP_CONF_DIR`, or write the host as `hdfs://host:port/path`. In the browser, set `RUNMAT_WEBHDFS_URL`. |
| `in the browser is signed by the RunMat server for a project` | `s3://` or `gs://` in the browser without a project. Open a project, or pass `remoteLocations.projectId`. |
| `storage request not signed` | The RunMat server refused to sign. With "sign in", the session token is missing or expired. With "an organization admin adds the bucket", the organization has no storage connection for the bucket. A write through a read-only connection is also refused. |
| `wasbs:// in the browser needs a SAS token` | Set `AZURE_STORAGE_SAS_TOKEN`. |
| `changed after this run pinned it` | A pinned remote input changed during the run. Run again to read the new version. |
| `restricted to its selected files` | A cloud-project run used a remote location that is not listed under Remote inputs. Add it there. |
| `remote locations are turned off on this host` | The host disabled remote locations (`RUNMAT_REMOTE_LOCATIONS` is off, or the host turned them off). |
| `renaming the folder ... is not supported` | Object storage cannot rename a folder. Copy the files, then delete the folder. |
| `cannot rename ... across storage locations` | A rename between buckets or schemes. Copy, then delete. |

## Read next

- [Datasets API](/docs/runtime/fs/datasets)
- [Storage connections](/docs/administration/storage)
- [RunMat Command Line Interface (CLI)](/docs/runtime/getting-started/cli)
- [Filesystem Abstraction](/docs/runtime/fs)
