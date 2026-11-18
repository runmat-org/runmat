# Extend array and container summaries

The first `summary` packet composes ordinary-host dense real numeric summaries
through the existing reducers. It does not introduce another reduction kernel.
`Size` and `Type` use the canonical shape/class metadata; statistic results
retain their rooted owners until the scalar structure is published through
`construct_struct_from_fields_in_optional_context`. Named subcalls request one
output, so a display-only outer invocation does not change reducer demand.
Display uses the existing numeric formatter and console recorder. One output
returns the structure without console writes; zero outputs returns no values.

The ordinary-table slice uses the same `summary_fields` and `reduction`
functions. It fixes the operating dimension to one, so one-row multicolumn
variables retain independent column statistics. The existing DataVariables
selector handles names, indices, masks, patterns, vartype and predicates;
its original table input remains rooted during callback selection. Selected
labels and metadata positions stay tied to the full source name order.
Nested structures publish Size, Type, Description, Units, Continuity and then
applicable statistics. Numeric columns preserve existing precision rules.
String columns use the missing-domain owner, including its distinction between
an empty string and a missing string; numeric statistics are inapplicable.

The authored `table/metadata.rs` accessor delegates to the canonical immutable
Properties reader and carries the original runtime authority. It does not
create another metadata store or mutate the table. Empty Continuity is
supported; nonempty typed continuity and custom properties fail explicitly.
Metadata-only summaries work for other canonical column shapes. Detail changes
standard-property console display, not the returned structure. A failed column
or selector publishes no partial structure or console summary.

## Compare the reference releases

The official [R2024b summary reference](https://www.mathworks.com/help/releases/R2024b/matlab/ref/double.summary.html)
is accessible and establishes numeric array summaries, default/explicit
dimensions, configurable statistics, table detail and variable selection.
The [current release history](https://www.mathworks.com/help/matlab/ref/double.summary.html)
identifies enumeration counts as R2026a. Its statistics table identifies
integer default standard deviation as R2026b, excluding int64/uint64. This
packet keeps the earlier integer default without Std. It does not import the
current timetable TimeStandard field into the target contract.

The official R2026a HTML release URLs on www, uk and es could not be retrieved
on 2026-11-18. An exact R2026a MATLAB result is still required for disputed
metadata, applicability, errors and display. Current reference examples and
the archived R2024b contract establish a source starting point, not a completed
release qualification.

The archived [R2024b table-variable guide](https://www.mathworks.com/help/releases/R2024b/matlab/matlab_prog/rename-and-describe-table-variables.html)
also supplies a two-column blood-pressure result with the exact metadata field
order and classes used here. Its example shows Description and Units as
character vectors and an empty Continuity field. The existing summary fixture
now combines this metadata with double, single and missing/empty string data,
reordered selection, a real numeric predicate, display modes and one-row data.

## Reuse these owners for the remaining forms

| Remaining form | Existing authority | Required next contract or oracle |
| --- | --- | --- |
| Remaining table variable metadata | `table/object/selectors.rs::parse_data_variable_selector`, canonical table geometry, Properties and variable storage | Nonempty typed continuity/custom-property projection, duplicate selections, and the remaining column statistic owners |
| Remaining timetable row times | Canonical RowTimes column and shared exact-affine duration inspector | Pinned singleton, irregular, datetime/calendar and DST classification; do not invent cadence or reduce datetime serials |
| Remaining categorical statistics and structured category/logical counts | Canonical categorical observation view, ordinal median and logical typed storage | Exact Categories/Counts or logical field names, classes and order; remaining explicit applicability and bound-method discovery |
| R2026a enumeration counts | Canonical enumeration class/member registry and underlying values | `Members`/`Counts` shape, member order, underlying-type defaults and aliases; never reconstruct enum identity from display text |
| Datetime, duration and calendarDuration | Existing component, missing-value, typed replacement and reduction owners | Exact statistic classes and metadata; preserve timezone and calendar semantics without reducing raw serial components as substitutes |
| Character, string and cell text | Canonical missing-domain and shape owners | Per-container Size and NumMissing shape/class, especially multirow character arrays and empty/missing text |
| Custom Statistics callables | `CallableDescriptor` selected callable and `RepeatableCallable::invoke_rooted` | Pre-first-poll selected source/receiver, callable field naming and duplicate names, output shape validation, argument/return roots and typed semantic-error omission |
| Structured numunique/nnz and remaining allstats classes | Existing count producer described below | Exact returned field names/order and class applicability; allstats requires every applicable result, not a truncated list |
| Sparse numeric arrays | Canonical sparse storage and reducer admission | Preserve implicit zeros and class without densification shortcuts; qualify each applicable reduction |
| Tall/distributed tables | Existing partitioned table and execution-owned scheduling owners | Reference supports tables, not ordinary distributed numeric arrays; unsupported options and omitted expensive statistics must match the target |

Function-error omission is a shared lifecycle boundary. MATLAB omits a
statistic when its function fails. This packet propagates unexpected errors;
it never treats cancellation, resource denial, stale authority or transport
failure as a missing statistic. Several existing numeric errors still have an
unclassified failure origin. Complete omission needs a positive typed
language-error contract at the selected callable/reduction boundary. Matching
error messages or identifiers cannot grant that authority.

## Display counts through existing reducers

The archived R2024b Statistics table documents numunique as distinct nonmissing
elements and nnz as nonzero nonmissing elements. Both selectors are available
for display with real dense numeric and logical inputs. Strings support
numunique and retain the known NumMissing default for both standalone arrays
and table columns. Floating numeric allstats expands the entire applicable
numeric list in the reference table, including both counts. Category Counts
does not apply to real numeric arrays. Integer dispersion applicability and
non-numeric allstats remain explicit unsupported forms.

Logical default/counts display uses the existing Boolean sum and not/sum along
the requested axes. Its private presentation labels are literal true/false,
without inferring corresponding public structure fields. Logical nummissing
retains the existing known numeric field. Other logical numeric statistics
remain unsupported until their applicability is qualified.

The sum owner supplies its existing checked output shape and inverse source
mapping through a narrow crate-private read-only bridge. Each numunique fiber
uses the canonical typed indexing plan, unique, ismissing, not and sum. No data
mirror or duplicate uniqueness/axis calculator is introduced. NNZ uses ne,
ismissing, not, and, and the same axis-aware sum. NaN is excluded; infinity is
nonzero; empty strings remain distinct from missing strings. All intermediate
values retain roots across awaits, and the existing finite workspace fence
remains before planning and publication.

The retrieved primary examples do not show the exact returned structure fields
for either counting selector or logical Counts. Structured requests containing them fail before
publication. Display uses the documented selector spellings through the existing
console formatter, without claiming MATLAB's exact layout. The existing known
statistics and their structured outputs stay unchanged. This is a real display
consumer of the same count producer that can later publish verified fields.

Request these minimal R2026a oracle results before removing the fence:

```matlab
A = [0 NaN; 1 1; 1 Inf];
s = summary(A, Statistics=["numunique" "nnz"]); disp(fieldnames(s)); disp(s)
s = summary(A, Statistics="allstats"); disp(fieldnames(s)); disp(s)
s = summary(logical([1 0; 0 1; 1 1])); disp(fieldnames(s)); disp(s)
C = categorical(["a" "b"; "b" ""; "a" "b"]);
s = summary(C); disp(fieldnames(s)); disp(s)
```

Also request row/all/multiple-axis and empty counting shapes, category order,
ordinal default extrema and missing-category counts. Dataset.summary belongs
to a different type and does not establish this API's Values/Counts schema.

Character/cell defaults have a separate shared-owner blocker. The current
missing detector marks trim-empty character rows as missing and recursively
uses that rule for cells. The official [ismissing release history](https://www.mathworks.com/help/matlab/ref/ismissing.html)
says character
arrays have no standard missing value since R2022b. Summary does not broaden
these classes through the mismatched owner. Correct that canonical contract and
its affected consumers before admitting them; do not add a summary-only mask.

## Preserve the categorical dictionary during summaries

The existing categorical label view now borrows its physical shape and ordinal
flag and validates the original dictionary's nonmissing, nonempty, unique
labels. Its reusable observation-mask projection delegates every observation to
the unchanged exact typed decoder. None selects undefined observations; a
dictionary label selects that category. Fractional, out-of-range and otherwise
malformed nonmissing codes fail instead of becoming undefined. These ordinary
host projections recheck unrestricted policy and cooperate during scans.
Managed contexts refuse them before allocating workspace.

Summary reduces each rooted mask with the existing axis-aware sum. It retains
every declared category in order, including unused levels, without rebuilding
codes or deriving identity from formatted labels. Counts use private cell rows
of label and count-array Values during display preparation. Labels can contain
spaces or match Size/Type without becoming struct keys. The common summary
formatter renders actual reduced arrays for every category, preserving numeric
group shapes rather than the abbreviated shape-only cell display. No private
Counts payload is returned to the caller.
For table variables, high detail displays the prepared category rows; low detail
keeps the ordinary per-variable metadata and selected NumMissing/extrema fields.

Nonordinal defaults display counts and NumMissing. Explicit counts omits the
undefined count; explicit nummissing can return the known numeric field through
the same producer. The generic ismissing builtin currently has no categorical
branch. Summary uses the categorical observation-mask owner instead of its
scalar-false fallback. Ordinary ismissing remains a separate follow-up; neither
its behavior nor MAT restoration/codecs change in this packet.

The archived [R2024b countcats reference](https://www.mathworks.com/help/releases/R2024b/matlab/ref/categorical.countcats.html)
shows summary results with declared category order, undefined counts and
row/column groups. The archived summary reference restricts categorical dim to
a scalar and lists nonordinal counts/nummissing versus ordinal additional
min/median/max defaults. The implementation accepts scalar dimensions,
including dimensions beyond the source rank, and shares sum's checked output
geometry for multidimensional groups. It rejects all and dimension vectors.
Ordinal min/max call the existing categorical extrema owners. Median now uses
the canonical median, rounding and checked categorical replacement owners.
Ordinal default display includes counts, NumMissing, Min, Median and Max;
explicit known statistics can return their native categorical fields without
Counts. Structured defaults remain fenced by the unresolved Counts schema.
The exact [R2026a median reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/double.median.html)
establishes the category-position midpoint and upward half-category tie rule.
Summary requests omission of undefined observations. Its existing fixture now
covers typed Median fields and full ordinal default display.

The R2026a summary HTML archive still could not be retrieved on 2026-11-18.
Structured category Counts needs an exact oracle for field names, field order,
category-label container class/orientation, count matrix layout, and whether
metadata remains present with Statistics='none'. Request row and column vectors,
a 3-by-2 matrix, trailing-dimension and empty/all-undefined cases, plus unused
categories. Verify Detail low/high interactions with explicit counts and none,
including category metadata in structured output. The pinned median algorithm
now supplies the ordinal middle/missing rules; exact zero-total-weight behavior
and broader empty numeric classes remain separate qualification questions.
Older dataset.summary and third-party emulations do
not establish these release contracts. Current enumeration Counts is recorded
as R2026a, while default integer Std was added in R2026b; neither change grants
a categorical structured-output schema.

## Summarize linear elapsed-time arrays

Standalone duration arrays now share the timetable duration statistic projection.
The canonical duration owner borrows its existing real host component without
materializing a scalar tensor, and replaces only that component through the
existing rooted object transaction. The original Format and metadata survive.
The summary owner calls its existing numeric reducers, returning duration
statistics and numeric missing/counting results. It introduces no reduction
kernel or storage format. Default Min/Median/Max/Mean/Std and NumMissing follow
the archived R2024b statistics table; explicit sum, quartiles, range and mode use
the same linear projection. Dimensions use the existing scalar/vecdim/all
controls. Variance and allstats stay unsupported, and structured numunique/nnz
retain their schema fence. Empty duration inputs support only none/nummissing;
the exact class/shape of other empty results remains unqualified. Duration data
variables inside tables remain metadata-only in this packet.

The existing timetable fixture now compares standalone and row-axis results,
then exercises matrix missingness, joint all-dimension statistics and variance
refusal. The finite ledger fixture includes a standalone duration input. No
builds or test executions were run for this checkpoint.

Absolute/zoned timetable support requires a canonical instant/timezone and
calendar-regularity owner. The current datetime model retains serial days and
Format, with no retained source TimeZone. RFC3339 parsing converts through the
selected local clock. Reading a serial cannot recover the original zone or
establish calendar/DST cadence. Do not add summary-only reconstruction. The
unversioned coordination request `sister-comms/073-summary-counts-oracle.md`
records the precise R2026a structured Counts observations still required.

## Summarize supported timetable axes

Timetable summaries put the canonical row-time dimension label before selected
data variables, including when DataVariables selects none. The timetable owner
retains the real RowTimes generation and supplies read-only duration metadata.
Its exact-affine scan is shared with padding. Padding retains its original
finite admission, cooperation budget, rejection criteria and output owner.

For finite ascending duration times with at least two exactly affine values,
the row summary contains Size, Type, SampleRate, StartTime, requested statistics
and TimeStep, in that order. SampleRate is measured in samples per second.
StartTime and TimeStep are real duration objects. Duration statistics reuse the
same reducers on the canonical elapsed-day component; atomic object replacement
restores the original class and presentation metadata. NumMissing uses the
actual temporal missing-value owner. Variance remains unsupported until its
unit/output-class behavior is qualified.

The archived [R2024b timetable Properties reference](https://www.mathworks.com/help/releases/R2024b/matlab/ref/timetable.html)
defines empty SampleRate, StartTime and TimeStep as numeric NaN. Empty duration
axes support Statistics='none' and 'nummissing'. Other empty temporal statistic
shapes/classes require a MATLAB oracle. Singleton, nonexact/irregular and
datetime/calendar axes fail explicitly. The archived summary example uses a
monthly datetime axis; elapsed-day storage cannot establish that calendar step.
Required R2026a witnesses are the empty-axis summary field set and order,
singleton cadence, near-regular tolerance, irregular metadata/statistics, and
calendar/timezone/DST classification. Current raw numeric row-time support is
outside the R2026a target. No TimeStandard field is introduced.

## Bound the next managed slice

Finite-managed invocations currently fail before option vectors, text buffers
or result fields are planned. This is an explicit unsupported frontier. The
scalar structure destination already has an exact owner, but option lists,
dimension controls, metadata tensor/text construction, retained result slots,
subcall argument transformations and display buffers need one selected managed
admission path before the fence can be removed. Start with structured output;
do not infer that bounded reducers make display formatting bounded.

Subcalls retain input/result roots across awaits. Each suboperation and the
final publication recheck the original unrestricted policy. No result is
published after a failed subcall. A partially written console stream can still
precede a later console/host failure; display is not a transaction.

## Qualify this packet

The focused `data_summary::tests` fixture covers default missing-aware
statistics, class/shape metadata, additional statistics, selected dimensions,
quartiles/range/mode, exact wide-integer extrema, single storage, output versus
display, and explicit unsupported/managed boundaries. Its table extension uses
canonical construction and Properties assignment, double/single/string columns,
multicolumn metadata, original labels, reordered and abbreviated logical
selection, a real numeric predicate, metadata-only results and both display
detail modes. The timetable extension covers a renamed duration axis, default
and selected statistics, numeric/string columns, axis-only selection, preserved
duration metadata, display, empty metadata/NumMissing, and explicit cadence and
managed-context boundaries. Count fixtures exercise scalar/row/column/vector/all
geometry, exact adjacent uint64 identity, NaN/zero/infinity, empty slices, string
missingness, numeric allstats display, logical default display, table and
duration-timetable counting display, and structured-publication fences. The
existing mode fixture also covers all and multiple axes. Run the existing
categorical label-view fixture for the projection seam. Its summary extension
uses real constructors, declared/unused labels, undefined observations,
row/column/ND/empty groups, finite rejection, table selection/display and existing
ordinal min/median/max and ordinal default display. Structured Counts and
unsupported axis cases stay asserted. Run the existing paddata fixture as well to qualify the shared scan's
unchanged finite and ordinary behavior. No builds or tests ran for this source
checkpoint. After central composition/catalog/Wasm registration,
run the fixture through the normal Runtime harness and the catalog examples
through the existing compiled example harness. Keep actual hashes and results
with the qualification record. Native source composition does not establish
browser registration or live language behavior.
