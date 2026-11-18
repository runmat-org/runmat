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
weighted support are documented. Integrate that path through the same median
and rounding owners and canonical categorical replacement, preserving the
original dictionary, ordinal flag and metadata.
