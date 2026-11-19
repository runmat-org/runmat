# Workspace streaming protocol

Read a workspace as pages of file metadata. Each file names an immutable
version and its size and SHA-256. Fetch those versions through the project's
authorized file transport and verify every stream before making it available
to the caller. A captured collaboration document needs an immutable version
of the accepted document frontier; a read of its current file head can return
different bytes.

The provider selects the entire inventory at one revision. Every continuation
cursor belongs to that project, actor, scope and revision. The provider can
retain the selected inventory or stop with a conflict if it can no longer
serve that revision. The client must discard a partial capture on conflict.
Entries use strictly increasing relative paths in UTF-8 byte order. The
provider returns a cursor only when another nonempty page exists. An empty
workspace is one empty page without a cursor. A successful empty file still
has a size and SHA-256.

An authorized selection with an absent directory has a distinct
`missing_root` outcome and revision. A read-only caller treats it as
not found. A writer can stage changes against that revision; the server
creates any necessary directories only during atomic publication. An
existing empty directory has a different revision. A missing root cannot
replace a page in a traversal, and the project root is never missing.

## Publish one atomic change

1. Upload changed file contents through the project file transport. Finalize
   each upload as staged content so the provider can verify and retain its
   bytes without changing a visible path or document. Keep the opaque staging
   receipt rather than using the associated storage key as a grant.
2. Open an invisible publication using a new publication ID, the capture
   scope and its revision. Send the ordered edits in bounded pages. The
   provider accepts only the next offset, or an exact replay of an accepted
   page. Replaying a page returns its original acknowledgement. Reusing the
   ID with another header or an accepted offset with different edits fails.
3. Finalize by publication ID, edit count and fingerprint. The authority
   checks the complete transcript from its durable records and verifies each
   staged upload's original project, actor, completed status, size and digest.
   It applies current quota, path and read-only policy, then rechecks the
   revision and commits the publication and receipt atomically. It emits the
   existing notification after commit. If finalization's result is unknown,
   look up the original ID and fingerprint. Lookup does not reopen uploads
   or require that staging still exist.

Control bodies use CBOR. Each page carries at most 256 entries and each
control body at most 4 MiB. A publication may use as many pages as needed.
The protocol has no total workspace byte or file-count budget; storage quota
and upload limits still apply.

## Transcript identity

The shared Rust implementation hashes an unambiguous byte stream with
SHA-256. Encode strings as an unsigned eight-byte, big-endian UTF-8 byte
length followed by those bytes. Numeric counts, offsets and sizes are also
unsigned eight-byte, big-endian values. IDs, revisions and SHA-256 values
are their raw bytes. Encode edits in order:

- 0x01: write path, opaque staging ID, size, SHA-256.
- 0x02: removal path.
- 0x03: rename source path and destination path.

For a publication, hash the ASCII domain `runmat-workspace-publication-v2`
with a trailing NUL, followed by its ID, root, exclusion count, exclusions
in request order, expected revision, each edit, byte 0x00, and the edit
count. The same ordered edits have the same fingerprint regardless of page
boundaries. For a page replay, hash the ASCII domain
`runmat-workspace-edit-page-v1` with a trailing NUL, followed by the
publication ID, starting offset, next offset and the page's edits.

Tests in the contract crate include byte-exact fingerprint vectors with a
non-ASCII path. Transport integration must deploy the matching contract at
both ends.
