# Stage large Browser workspace transactions outside Wasm memory

The selected cloud execution worker can supply an exclusive, disposable scratch
object to Rust before a workspace transaction begins. The transaction still
uses the original authenticated provider for manifest paging, signed transfer,
conditional publication and receipt recovery. Its synchronous artifact
algorithms read and write through the existing `WorkspaceAccess` interface.

## Worker storage and retirement

The worker asynchronously opens one fresh [OPFS synchronous access handle](https://fs.spec.whatwg.org/#dom-filesystemfilehandle-createsyncaccesshandle).
It holds an exclusive Web Lock until it closes the handle and removes the exact
file. A bounded cleanup pass considers only files whose names match the worker
scratch namespace and whose locks are available. No project paths, credentials
or OPFS directory handles cross the scratch interface. Rust accepts only the
selected provider's pre-opened handle and availability allowance. The provider's
retirement signal or the operation's abort signal disables access; completion
and drop close the original backing.

Browsers without the required dedicated-worker OPFS or Web Locks retain the
existing bounded resident path. An advertised capability that refuses to open
returns an error; the transaction does not silently switch storage or network
routes. The normal Wasm resident budget is unchanged. Disk-backed capture
charges its index and working buffers against that budget, while OPFS quota
separately limits stored bytes. The private arena keeps replaced extents until
the transaction ends, so mutations can require additional disk space.

## Synchronous transaction view

The existing MemoryFS owner tracks paths, versions, permissions and compact
extent records. Scratch stores the file payloads. Ordinary private writes can
flush on close, as they do in the resident view. A project download replaces
an extent only after its full pinned digest verifies and the transfer explicitly
flushes it. A manifest entry with the canonical empty
digest needs no byte-transfer call. Captured bytes are read and written in
parts no larger than 256 KiB; a caller explicitly requesting an owned result
must fit the remaining resident allowance.

## Qualify the selected route

The standalone qualification pair runs `workspace_streaming_browser_witness`
against the private `production_http_postgres_browser_large_wasm_workspace`
test using isolated PostgreSQL, MinIO and Chromium. The witness captures
10,001 empty files, a marker and a 146 MiB file under a 16 MiB fixture budget.
It verifies the full
original and published bytes through the synchronous scoped view, ensures
staged changes are invisible, and recovers the exact receipt after the first
finalization response is dropped. The fixture checks page and byte-part
bounds, one concurrent part, and closure of both scratch handles. This test
does not qualify packaged Desktop, CLI or native scratch. The separately
bounded checked-source snapshot API still returns owned file vectors.
