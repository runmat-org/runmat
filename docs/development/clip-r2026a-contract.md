# Clip selected table variables within host limits

`clip` keeps each selected column's native type and row count. With
`ReplaceValues=false`, the table owner retains the original columns and appends
the clipped columns. Finite managed execution uses the same numeric, temporal
and categorical selection kernels as replacement.

The append route admits rooted result slots before evaluating columns. Names use
the existing `_clipped`, `_clipped_2`, … sequence through exact text allocation.
The table owner constructs the combined variable record and grows VariableNames,
VariableUnits and VariableDescriptions through exact native array owners. New
unit/description entries are empty. One object replacement publishes the
variables and both Properties aliases. Row names, timetable row times and other
Properties fields retain their original owners. Empty selection returns the
source value unchanged. Existing metadata aliases can retain promoted claims
after an output drops; final release requires retiring those input aliases too.

Name, index, short logical, vartype and predicate selections support this managed
route. Both allocation policies accept row and column character vectors, string
arrays, and cell arrays of variable names. Numeric and logical selectors still
require vectors. The existing callback owner invokes each selected predicate
once. Append uses those results.

The shared Pattern matcher selects whole variable names. Finite sessions can
use literal patterns, escaped literal alternatives, composed decimal runs,
and one wildcard run with a literal prefix or suffix. It charges work within
long patterns and variable names and checks the original selection after
cooperative turns. Other regexes use the existing unrestricted compiler.
Its outer text anchors stay fixed when an authored expression uses line
anchors. Scalar `regexpPattern` options retain their scope when combined
with `|`, and saved legacy patterns retain their existing behavior.
Finite compilation of general regexes still requires a compiler and
executor that admit their scratch storage. Lookaround, atomic groups,
possessive quantifiers, and expression arrays remain outside this intake.
Sparse and provider-resident clipping remain unavailable.

## Use the R2026a bound forms

The official [Japanese clip reference](https://jp.mathworks.com/help/matlab/ref/clip.html)
is explicitly labeled R2026a. It documents scalar/compatible array bounds and
one-row table bounds for mixed variables, plus DataVariables and ReplaceValues.
Its example appends `num_clipped` and `dt_clipped` while retaining the original
table variables. The current English page is labeled R2026b and additionally
lists per-element tabular and timetable bounds. Those forms are excluded from
this R2026a implementation.

The `_2` collision sequence preserves the existing RunMat table naming owner;
its exact MATLAB collision parity still needs an independent R2026a receipt.
NaN bounds, mixed-class conversion edges, zoned datetime comparisons and ordinal
text-bound edge cases also need reference qualification. Host source coverage
does not establish GPU/distributed execution or generated-code capability.

Create zoned datetime variables and bounds from POSIX time in UTC, with a fixed
offset, or with an exact name from the pinned IANA database. The table owner
reads the row count from the datetime shape. The clip
kernel compares exact instants and keeps the input variable's TimeZone and
Format. Replacement keeps the column name; append leaves the original variable
unchanged. The R2026a table example establishes the one-row bound and append
forms. The table path uses the same instant comparison as a standalone array.
Repeated local times at a DST transition still have distinct POSIX instants.
Civil-time conversion, zoned RowTimes, datetime indexing and joins on zoned
keys remain outside this implementation.

The sparse mapping owner (`math/elementwise/sparse.rs::map_sparse_real_values`)
currently materializes stored values through f64 and can create a dense result
when zero maps to a nonzero value. It has ordinary Vec workspace. It cannot
establish finite typed sparse clip behavior or its MATLAB output-storage contract.
The clip catalog forbids resident execution, and no clip provider operation is
declared. These existing owners do not justify a gather/densification fallback.

The precise remaining observations are recorded in
[the R2026a oracle request](clip-r2026a-oracle.md). This includes append-order
qualification: the current ordinary selector returns explicit name/index order,
while the managed selection bitmap traverses source order. The reference example
uses matching orders and does not settle that distinction.

## Qualify the source checkpoint

Extend the existing clip fixtures rather than introduce a second harness:

- `finite_table_replacement_selectors_borrow_names_and_retain_native_columns`
  covers exact uint64 append, collision handling, metadata growth, timetable
  RowTimes retention and final zero ledger after retiring input aliases.
- `managed_clip_capacity_and_turn_cancellation_release_partial_storage` exercises
  denied/cancelled append through the same owner.
- `finite_clip_uses_the_documented_composed_decimal_selector` checks the
  documented decimal run, ordered alternatives, wildcard newline modes,
  exact whole-name selection, and refusal to compile an unrestricted regex
  under finite allocation. The existing compiled Pattern fixture also covers
  both OR operand orders and preserves the shared count and extract routes.
- The existing catalog inference fixture retains class identity and drops stale
  object property/schema facts after clipping.

These fixtures have not been run in the source-only lane.
