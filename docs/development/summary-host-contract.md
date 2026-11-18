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
| Categorical and logical counts | Categorical dictionary/countcats and logical typed storage | Pinned Categories/Counts or logical count field layout, undefined counts, ordinal defaults and multidimensional shapes |
| R2026a enumeration counts | Canonical enumeration class/member registry and underlying values | `Members`/`Counts` shape, member order, underlying-type defaults and aliases; never reconstruct enum identity from display text |
| Datetime, duration and calendarDuration | Existing component, missing-value, typed replacement and reduction owners | Exact statistic classes and metadata; preserve timezone and calendar semantics without reducing raw serial components as substitutes |
| Character, string and cell text | Canonical missing-domain and shape owners | Per-container Size and NumMissing shape/class, especially multirow character arrays and empty/missing text |
| Custom Statistics callables | `CallableDescriptor` selected callable and `RepeatableCallable::invoke_rooted` | Pre-first-poll selected source/receiver, callable field naming and duplicate names, output shape validation, argument/return roots and typed semantic-error omission |
| numunique, nnz and allstats | Existing unique, comparison, missing masks and reduction owners | Axis-aware distinct nonmissing counts and nonzero/nonmissing counts; allstats requires every applicable result, not a truncated list |
| Sparse numeric arrays | Canonical sparse storage and reducer admission | Preserve implicit zeros and class without densification shortcuts; qualify each applicable reduction |
| Tall/distributed tables | Existing partitioned table and execution-owned scheduling owners | Reference supports tables, not ordinary distributed numeric arrays; unsupported options and omitted expensive statistics must match the target |

Function-error omission is a shared lifecycle boundary. MATLAB omits a
statistic when its function fails. This packet propagates unexpected errors;
it never treats cancellation, resource denial, stale authority or transport
failure as a missing statistic. Several existing numeric errors still have an
unclassified failure origin. Complete omission needs a positive typed
language-error contract at the selected callable/reduction boundary. Matching
error messages or identifiers cannot grant that authority.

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
managed-context boundaries. Run the existing paddata fixture as well to qualify
the shared scan's unchanged finite and ordinary behavior. No builds or tests ran
for this source checkpoint. After central composition/catalog/Wasm registration,
run the fixture through the normal Runtime harness and the two catalog examples
through the existing compiled example harness. Keep actual hashes and results
with the qualification record. Native source composition does not establish
browser registration or live language behavior.
