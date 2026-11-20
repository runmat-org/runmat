# Half-precision storage in RunMat

`HalfArray` holds column-major binary16 components and the original dimensions.
Real elements occupy two payload bytes. Complex elements hold adjacent real and
imaginary binary16 components, including when the imaginary part rounds to zero.
The shared shape, typed payload, and intrinsic object retain their own exact
allocation claims in a managed construction. Copies of the object share these
owners until the last alias drops.

The host converter reads dense logical, single, double, and fixed-width integer
storage, including canonical dense complex storage. It rounds directly to
binary16 with ties to even. It preserves signed zeros, handles subnormals and
rounds overflow to signed infinity. Raw bit ingress stays separate from numeric
conversion so a future typed codec can preserve every stored pattern.

The [R2023b MATLAB Coder reference](https://www.mathworks.com/help/releases/r2023b/pdf_doc/coder/coder_ref.pdf)
documents `half(v)` as a shaped numeric object. The
[current `half` reference](https://www.mathworks.com/help/fixedpoint/ref/half.html)
also specifies complex input and `isobject` behavior for MATLAB simulation. The
archived R2026a page and a runnable R2026a oracle were unavailable. The storage
tests establish IEEE binary16 conversion, not a complete MATLAB language or
code-generation contract.

The staged Runtime constructor checks the input form, roots the source,
and reserves the shape, payload, and intrinsic object together under the
selected host budget. It fills the matching binary16 backing in chunks
through the invocation's existing cooperation policy. Cancellation before
publication drops the staged output and releases its claims. The language
constructor remains unregistered.

The Runtime index planner uses the issued object's shape for scalar, empty,
and N-D parenthesis reads. Indexed writes and growth reuse the dense numeric
selection layout and column-major relocation. A store rounds the incoming
component once and stages a fresh destination, so aliases keep their original
bits. A real selection can grow into complex storage. Linear deletion uses
the same vector survivor rules as ordinary numeric arrays. Matrix and
higher-dimensional deletion, and release-specific mixed half assignment
behavior, remain unqualified.
The one-argument `single` and `double` conversions widen an issued half
object into their existing host numeric arrays, preserving shape, zero sign
and complexity. The host widener cooperates with the selected execution
service and does not stage a GPU output. Numeric class queries, mixed
arithmetic and other casts still need dedicated dispatch. The host conversion does not
materialize sparse or device payloads. Those routes need their own compatibility
evidence and selected owners. The current workspace codec refuses the
native payload, and the MAT path refuses it before calling user serialization
hooks. No dtype, cache, or wire representation silently stores half data as
single, double, or an integer array.
