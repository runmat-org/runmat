# Admit memory before Parquet decoding

Keep the finite-workspace gate closed while Parquet and Arrow 59.1.0 use
allocators that RunMat cannot control. The selected range owner reserves
physical input bytes before the filesystem fills them. That reservation
does not pay for the decoded footer, schema, pages, or output arrays.

## Start with one budgeted footer allocation

Add an opt-in, fallible allocation seam in the existing upstream footer
decoder. Begin with the Thrift row-group list: in
`parquet/src/file/metadata/thrift/mod.rs`, the decoder currently calls
`Vec::with_capacity` using the declared list count before reading its entries.
The public `ReaderProperties` and `ParquetMetaDataPushDecoder` cannot attach
a budget at that site. Do not preparse the footer or estimate an allocation
from its encoded length.

The smallest useful interface accepts a checked allocation layout and returns
a fallible reservation whose ownership follows the actual block. The decoder
should take this interface as an explicit option on its existing producer.
The default producer keeps existing behavior. The managed producer must:

1. Derive the capacity from the decoder's actual element type and operation
   using checked layout arithmetic.
2. Obtain a claim before allocating the block. Use the selected
   `HostControlAllocationOwner` for the RunMat adapter; keep its error as the
   cause of a decode failure. The dependency-facing interface must not depend
   on RunMat or allocate an uncharged boxed claim.
3. Hold the claim through transfer from parsing scratch into retained metadata
   and release it when the last owner of that allocation drops. If growing
   needs a second live block, charge both until the old block is freed.
   Release a claim if allocation or decoding fails.

Test this seam in the dependency before exposing it in RunMat. Decode valid
footer bytes through both producers and compare the metadata. With insufficient
capacity, assert that the allocator never receives the rejected layout and
that the decoder returns the original capacity error. Use a footer truncated
after an ordinary list header to check refund on a parse error. Keep the
decoded metadata alive to verify that claim lifetime matches its backing.
Once this narrow producer is real, connect it to the shared `ParquetFooter`
boundary in `crates/runmat-runtime/src/execution/native_parquet.rs` and reuse
the measured selected range fixture. None of these results qualifies the
remaining decoder.

## Complete the allocation path before enabling it

- Apply the same admission to the rest of Thrift metadata, strings, nesting
  and the embedded Arrow schema. Omitting embedded schema can lose temporal
  or other column identity.
- Use the same fallible owner for compressed ranges, page and codec buffers,
  levels, validity, offsets, dictionaries, and Arrow arrays. The current
  `decode_page` reserves from the page header, and some codecs grow the output
  before its size is checked. Arrow's `MemoryPool::reserve` is infallible and
  buffer `claim` attaches to storage after allocation; it cannot replace this
  interface.
- Admit worker IPC ingress and Arrow-to-RunMat conversion in the parent.
  Linux and Windows contain the selected decoder child; the parent currently
  still resolves the footer and schema in stock Arrow, decodes the IPC batch,
  applies predicates to nullable values, and assembles typed columns.
  Measured final column assembly does not pay for the preceding conversions.

Use the real pinned multi-file and worker fixtures for acceptance. Verify a
valid finite read, pressure at each independently allocated stage, no cursor
advance or partial output on failure, and refund after cancellation, snapshot
replacement, or release of the output. Keep the ordinary path and process
selection unchanged until those checks pass.
