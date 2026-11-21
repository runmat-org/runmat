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

The `half(X)` binding uses the selected Runtime constructor. It validates and
roots the input, then reserves the shape, payload, and intrinsic object under
the selected host budget. It fills the binary16 storage in chunks through the
invocation's existing cooperation policy. Cancellation before publication
drops the output and releases its claims. Public native and browser acceptance
must exercise the registered binding; storage tests alone do not cover it.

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
service and does not stage a GPU output.

`eps`, `realmin`, `realmax`, and `flintmax` accept the `"half"` class
name or a half prototype in their `"like"` form. A complex prototype
produces a complex half scalar with a zero imaginary component. Passing a
half array to `eps` instead returns a real half array of the same shape;
spacing for complex input is computed at its half-precision magnitude.
The [Fixed-Point Designer release notes](https://www.mathworks.com/help/pdf_doc/fixedpoint/rn.pdf)
and the [simulation support table](https://www.mathworks.com/help/fixedpoint/ug/half-precision-code-generation-support.html)
document half support for these limits.

`sqrt` applies the principal square root to dense host half values. It keeps
the input shape and returns half storage. A negative real element promotes
the entire result to complex half. The implementation uses the ordinary
principal-root kernel and writes its result directly into the admitted
binary16 backing. Both the R2023b Coder reference and current MathWorks
support table list `sqrt` for half simulation. Exact R2026a signed-zero and
nonfinite behavior still needs an executable reference check.

`real` and `imag` return real half arrays with the input shape. They copy
the selected components without rounding. For real input, `real` shares the
value and `imag` returns positive zeros. `conj` shares real input and flips
only the imaginary sign bit of complex input. The host writer reuses the
shape and admits any new binary16 payload under the selected budget.

`logical(A)` reads real half storage directly. It treats both zero signs as
false, and subnormal nonzeros and infinities as true. Complex storage and NaN
raise the ordinary conversion error. The output uses the same shaped logical
storage and selected allocation policy as half classification. See the
[R2026a logical reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/logical.html)
and the half method list in the R2023b MATLAB Coder reference linked above.

The fixed-width integer conversions read each half component directly and
apply the normal RunMat integer conversion rules. For example, `int8` rounds a
half value of `2.5` to `3` and saturates positive infinity to `127`. Complex
arrays keep both components, and empty arrays retain their type and shape.
The cast writes into its final integer storage without building a single- or
double-precision array first.

The existing `isa` and `isnumeric` queries recognize issued half storage as
numeric. The [MATLAB `isa` reference](https://www.mathworks.com/help/matlab/ref/isa.html)
also lists half in the floating-point category. `isreal` checks the stored
representation. `isnan`, `isinf`, and `isfinite` classify the binary16
components directly and retain the input dimensions in their logical masks.
`allfinite` and the debugger's numeric check can stop at the first nonfinite
element without allocating a mask. In a managed call, the mask's shape and
logical bytes retain their own claims in the selected host allocation.

Mixed arithmetic and `cast`/`typecast` still need dedicated dispatch.
The host conversion does not materialize sparse or device payloads. Those
routes need their own compatibility evidence and selected owners. The workspace
codec refuses the native payload, and the MAT path refuses it before calling
user serialization hooks. No dtype, cache, or wire representation silently
stores half data as single, double, or an integer array.
