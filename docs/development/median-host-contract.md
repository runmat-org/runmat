# Preserve joint median slices and ordinal results

The official [R2026a median reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/double.median.html)
is accessible. It defines a vector of operating dimensions as one joint slice.
The previous host implementation and resident per-dimension hook loop computed
sequential medians. The matrix `[1 100;2 3]` distinguishes them: the joint median
is 2.5 and sequential medians produce 26.5.

The repaired vecdim owner borrows sum's checked reduction geometry, gathers
each complete fiber into one column with native storage, and calls the existing
single-axis median kernel once. That kernel owns sorting, include/omit missing
handling and exact integer midpoint rounding. Scalar, trailing-axis, all and
weighted forms retain their existing routes. The reorder requires unrestricted
host workspace and checks its policy during preparation and before return.

The resident owner declines joint per-axis chaining before provider effects.
Its existing checked readback and class/residency restoration path handles that
form. Scalar and all-dimension hooks keep their original admission and lease
checks. Renew provider fallback tests at the integrated source; no native or
hardware run accompanies this source checkpoint.

The reference defines default median of a 0-by-0 matrix as NaN. Default
unweighted 0-by-0 now delegates to the existing empty single-axis kernel as one
0-by-1 slice under an unrestricted host workspace guard. Explicit dimension
geometry and weighted validation do not change.
Include and omit modes both yield a missing scalar. The current empty kernel
emits double NaN for every numeric storage class. The reference's native-class
wording leaves single/integer empty-class qualification necessary; this geometry
repair does not settle that separate issue.

Existing median fixtures cover the distinguishing matrix, joint missing modes,
exact uint64 results and default-versus-explicit empty geometry. Run
`cargo test -p runmat-runtime median::tests` in the coordinator's normal harness.
No builds or tests ran in this isolated source lane.

For ordinal categorical data, the pinned algorithm chooses the nearest category
to the midpoint of the two central category positions, resolving half-category
ties upward. It can select an unobserved category between the samples. Native
categorical output, includeundefined/omitundefined, default inclusion and
weighted support are documented.

## Retain the ordinal source during reduction

The context-aware median entrypoint keeps the same language signature and Value
result ABI. Its selected RuntimeContext passes through parsing, the numeric
kernel, conversion/rounding subcalls and categorical replacement. The legacy
nanmedian compatibility wrapper captures its original context before first
poll and keeps its existing unsupported categorical boundary.

Ordinal preparation refuses finite-managed contexts before roots, dictionary
validation or parser scratch. It retains the original categorical generation
and a rooted numeric component across awaits. The categorical view validates
the dictionary and every code with the existing exact typed decoder. The
single MedianControl owner recognizes undefined-specific flags; runtime rejects
them for noncategorical data, and literal inference leaves their type-dependent
success dynamic. Generic include/omitmissing forms use the same parser.

The existing median kernel reduces valid positions. Canonical round implements
the positive-position midpoint tie rule, including an unobserved intervening
category. Float32 positions promote through canonical double conversion before
the midpoint; nonempty integer storage stays in the exact integer kernel.
Floating dictionaries larger than 2^52 are explicitly unsupported because the
numeric midpoint route no longer guarantees half-category precision.

The existing property replacement owner publishes reduced Codes against the
original object generation. Dictionary text, ordinal/protection flags, dynamic
and native metadata remain on that generation. Source, component and output
roots stay live during checked replacement and final code validation. No MAT or
categorical codec changes are part of this packet. Empty/all-undefined outputs
use the canonical missing code in a real categorical object.

Existing fixtures exercise consecutive and separated midpoint categories,
inclusion/omission, positive weighted selection, scalar/all/joint/trailing axes,
empty and all-undefined slices, native metadata, F32/integer components, failed
replacement atomicity, summary default display, and known structured Median
fields. The existing finite fixture checks explicit selected-context refusal
and compatibility-wrapper context retention across first poll. No builds or
tests ran. The coordinator's separate categorical table-shape accessor repair
is required for the combined tabular metadata witnesses; this packet does not
duplicate that change.

Remaining median requirements include finite-managed categorical workspace,
single/integer empty numeric output class, exact zero-total-weight policy,
temporal/tabular/distributed forms, and categorical bound-method registration.
The current categorical plain class registry has no median/min/max method map;
the global median(C) route is implemented. Structured summary Counts still
requires an exact R2026a schema oracle. These source changes do not establish a
complete median or summary qualification pass.
