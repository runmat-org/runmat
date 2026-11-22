# Preserve declaration facts for details

`details(A)` is not implemented or registered by this checkpoint. The first
source change preserves access to the facts its object display needs at the
normalized class declaration owner. It does not add an alternate formatter.

The pinned [R2026a details reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/details.html)
accepts any array, bypasses overloaded display, and shows property values only
for scalar objects. Object headers use fully qualified class names. The
[custom-display interface](https://www.mathworks.com/help/matlab/matlab_oop/custom-display-interface.html)
describes public, nonhidden properties in definition order and excludes inherited
abstract properties. Its current page is labeled R2026b; the precise inherited
ordering/abstract-property behavior still needs pinned qualification.

## Read facts from the original declaration

`ClassDeclaration::display_declaration` and the external declaration equivalent
return a borrowed typed view. Class names, declared kind, property names and
attributes remain references to that same declaration. The property iterator is
exact-size, double-ended and definition-ordered. It allocates no maps, vectors or
strings. `has_public_nonhidden_get` uses normalized GetAccess and Hidden facts;
private SetAccess does not hide a publicly readable property.

Local properties expose their original semantic attributes. External normalized
properties expose no original attribute list; that absence does not establish
whether an inherited property was abstract. The view describes declared
properties only. It does not resolve inheritance, invoke getters, add dynamic
properties, grant class authority or establish the availability of stored values.

The VM compiler's existing class-registration projection consumes this view.
It emits `BytecodeClassProperty::is_hidden = declared_hidden` in the
definition-ordered property vector. The optional canonical field preserves these
facts through script and function-registry artifacts.
The existing HIR declaration fixtures exercise local/external definition order,
hidden/public-get visibility, private-set visibility and borrowed identity.

## Retain facts in the selected Runtime receipt

The executable path carries declaration facts through the existing records:

1. `compiler/core.rs::hir_class_registrations_for_source` has the original class
   declaration and now visits its typed display view.
2. `BytecodeClassProperty` retains property order and optional Hidden evidence.
   Earlier same-revision payloads without that field retain unknown visibility.
3. RuntimeProperty and SelectedReceiverPropertyDeclaration retain optional
   inline PropertyDisplayFacts: declaration-local position, optional Hidden
   and optional property Abstract.
   Their HashMaps remain lookup owners; iteration order supplies no evidence.
4. SelectedReceiverDeclarations carries these facts inside the existing
   constructor-sealed projection. A later same-named registration cannot
   supply or replace an older receiver's facts.

Do not recover missing facts from a current same-named registry class, storage
field order, source-text guesses or an independently reparsed declaration.

The VM class-registration conversion enumerates the original instruction's
ordered property vector before constructing its lookup map. Both ordinary
class publication and exact selected products use that conversion. Earlier
same-revision bytes retain known positions with unknown Hidden. AOT registration
enumerates the existing NativeClassDeclaration property vector and preserves
its normalized Hidden attributes. The normalized optimization-class registration
paths likewise retain their declaration vectors' facts.

Literal registrations without that evidence explicitly carry `display: None`.
This is distinct from `Some(PropertyDisplayFacts { is_hidden: None, .. })`,
which knows declaration order, and from `is_hidden: Some(false)`, which proves
nonhidden status. No visibility is reconstructed from storage fields or a
current registry class. Checked class publication and receiver-declaration
construction reject duplicate or out-of-range known positions.

Property Abstract is independently optional in bytecode revision 28 and Native
IR revision 23. Omitted fields remain unknown and serialize omitted; explicit
null is rejected. The borrowed local declaration view retains bare, true, false
and negated literal evidence without evaluating attribute expressions. External
property declarations lack these original Abstract facts and retain unknown.
The existing VM/AOT property conversions carry the bit through the same records.
This does not alter Abstract or Sealed execution-control flags.

These Copy facts add no map, Arc, names, Values, execution lease or backedge.
They live in existing property records and follow those records' ownership.
This does not certify finite class-registration/container allocation, nor
grant a renderer allocation budget. Unknown visibility keeps detailed object
display unavailable. Inherited abstract-property ordering and complete
superclass/method surfaces still need qualification before rendering.

Class and method display attributes now use one optional DisplayAttributeFacts
record containing optional Hidden and authored Abstract evidence. RegisterClass,
BytecodeClassMethod, Native IR, ordinary RuntimeClass/RuntimeMethod and the
existing frozen receiver records carry these inline facts. They add no separate
map or Arc. Forwarding and same-class declaration comparison include the record.
The compiler and Native IR producer read the original declaration view, and
normalized standard method registration retains its already-owned attributes.
Other literal registrations remain explicitly unknown.

Current normalized source declarations can retain real Hidden/Abstract facts
without an original attribute list. The view preserves those existing fields;
an explicit authored boolean takes precedence. An unevaluated or duplicate
attribute remains unknown. This source projection does not infer evidence for
an older wire record that omitted its display facts.

Absent class/method records in earlier bytecode remain unknown; they do not
acquire false from execution flags or a later registry. Native IR already stored
normalized method attributes, so older Native IR method records retain those
actual booleans. A newer explicit record can retain unknown authored expressions
without falling back to those flags. Earlier Native IR class records have no
Hidden evidence and remain unknown. Optional objects and their optional booleans
reject explicit null, and known records participate in canonical identity.

Authored Abstract display evidence is independent of the existing execution
control. Literal Abstract=false and Sealed=false execution normalization has a
separate known presence-only issue; this bridge does not repair those controls.
Property/method Hidden=false and negated attribute syntax have separate source
repairs. Nonliteral attribute expressions are not evaluated by the display view.

SelectedReceiverDeclarations intentionally retains executable Ordinary methods;
constructor declarations stay in the existing selected product and separate
constructor binding. Do not widen that execution map to manufacture a complete
public-method list. Constructor display metadata on an issued receiver needs
an explicit non-executable owner before that list can be declared complete.

## Reuse the display and console owners

`formattedDisplayText` and `disp` already share the renderer under `io/disp`.
Their generic object fallback is not a privacy-aware default object formatter.
Extend that owner after the selected declaration receipt exists. Read only
public nonhidden properties through the canonical receiver/property authority;
do not read arbitrary object storage or call overloaded `disp`, `display` or
`subsref`. Keep dependent-getter failures and cancellation visible.

Nonscalar and empty object arrays list names without scalar value reads.
Dynamic properties need their actual Hidden/GetAccess metadata on the selected
scalar receiver. Deleted handles need the canonical validity owner. Inheritance needs
the exact selected ancestry, not a later registry publication.

The report publishes one completed entry through the session console, including
capture and diary. Finite workspaces admit the report plan and exact text
backing against the original invocation. Plain text consoles can list verified
members and classes; interactive actions require a selected host capability.

## Exercise the scalar property section

The test-only `io/disp/render/objects` path prepares property lines for an
issued scalar value object or live handle with complete local declarations.
It pins the issuing session and roots the receiver before any getter runs. It reads
public, nonhidden properties in declaration order through the default member
reader. A property with public GetAccess and private SetAccess still contributes a value.
Stored fields without a declaration never appear. The renderer formats each
result with the same member-value layout `disp` uses inside a struct.
The handle path checks native handle validity and the exact target class before
reading any property. Its default getter receives the original handle. The
renderer rechecks liveness and the exact declaration receipt after any getter.
If a getter deletes the handle, the renderer discards the partial listing.

The ordinary member reader propagates getter errors. Finite reports use the
stored-member path below and do not invoke a dependent getter. Local abstract
properties, dynamic dependent properties, and complete methods and events
sections remain open.
The receiver's ordinary method facts retain their original access, role and
display attributes, including unknown attributes. The property fixture emits
no console output and does not register `details`.

An issued object array with several elements lists declared properties without
reading values or dynamic properties from its elements. An empty selection
uses the exact declaration receipts retained by the existing object array
owner. The name list requires the same sealed class declaration throughout.
A matching class name alone does not qualify an array that mixes products or
lacks provenance. A one-element array uses the scalar property reader. Cells
and structs stay on the ordinary display route, even if they contain objects.
The internal report adds the fully qualified class, handle kind and array
dimensions. It renders ordinary CPU numbers, strings, cells and structs with
the same default formatter used for display. The report has one guarded
console entry under the original invocation, including capture and diary.
An unavailable declaration or failed property getter prevents publication of
that report. The renderer does not intercept a getter's own effects.

The property section walks the exact retained class ancestry. The nearest
declaration wins before visibility filtering, so a private or hidden member
cannot expose a public same-named ancestor. The section lists public,
nonhidden inherited declarations and excludes inherited abstract properties.
An inherited dependent property invokes its selected getter on the original
receiver through the default member reader.

A live scalar handle includes its public, nonhidden instance properties
from the dynamic-property owner. Nonscalar arrays use class declarations
only. The report snapshots the dynamic definitions and rejects names that
conflict with class declarations. It checks the snapshot and the captured
invocation before each member poll and before console publication. A getter
that adds, removes, or changes a dynamic definition invalidates the pending
report. A visible dynamic dependent property still requires support for its
getter before it can be displayed.

The staged order follows each class's declaration order, starting with the
receiver class and then its ancestors, followed by the instance dynamic
property order. The [R2026a property reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/properties.html)
distinguishes inherited properties, scalar dynamic properties, and nonscalar
class-only views. It does not specify combined detailed-display ordering;
that order needs an R2026a observation before public registration.

A names-only report includes public, nonhidden static constant declarations.
A scalar report formats double, fixed-width integer, logical and text
initializers retained by the receiver's issuing class. It only uses initializers
that class registration has already materialized, including numeric expressions
the compiler has folded. The declaration seal carries their type and value,
and owns its own immutable constant text without retaining runtime allocation
claims. No getter runs to read a constant. The nominal static-value map may
contain a newer class with the same name; the report never reads it. An
unsupported or missing initializer prevents scalar publication before any
property getter runs. Names-only reports still list the constant.

For a scalar ordinary handle that has already been deleted, the report
prints its fully qualified class in the deleted-handle state and skips property
reads. A one-element object array takes the same scalar route. The receiver
must still retain the exact issuing class receipt in the selected session;
a failed validity check alone cannot identify a deleted object. If a getter
deletes a previously live receiver, the operation discards its partial report.
See MathWorks' [default object display example](https://www.mathworks.com/help/matlab/matlab_oop/class-with-default-object-display.html)
and the [R2026a handle validity reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/handle.isvalid.html).

## Project a real superclass list for plain consoles

The report lists nonhidden superclasses from the receiver's sealed ancestry,
including the intrinsic `handle` base where applicable. It omits ancestors
with a known Hidden flag and refuses unknown visibility before invoking any
getter. The plain-text section uses the nearest-first order retained by the
class receipt. The pinned [R2026a `details` reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/details.html)
requires nonhidden superclasses; exact list ordering and footer placement
still need an R2026a observation. The existing `superclasses` builtin
resolves the nominal class against current registration, so the report
does not use it to identify a receiver's issuing class.

`ConsoleEntry` and the Wasm console payload carry stream, text, and timestamp.
Portable console records carry sequence, stream and text. The Runtime host
console port consumes only stream and admitted text. Desktop escapes transcript
text before writing it to the terminal. The selected HTML Viewer and external
browser ports can open an explicit document, but neither port binds a click
to a console entry.

Object links need a typed capability issued for the selected class and
transcript record, with an owning host consumer that can open the exact
documentation or inventory and reject a stale selection. Keep the current
plain-text report until that exists. Complete method/event inventories,
arrays with deleted elements and unsupported array representations also need
their owning renderer.

## Report values in a finite workspace

The finite report shares the existing console writer for dense or sparse
numeric, logical, char and string inputs, and for structures that the nested
writer can represent. Structure-array reports list fields without reading
elements. Empty arrays retain their ordinary display descriptions. Resident
arrays report class and shape from their retained view without gathering data.

An issued value object supplies its own declaration and stored properties.
The report resolves nearest declarations before checking public GetAccess and
visibility. For a scalar object or a one-element object array, it reads only
the matching stored field or the issuing class's literal constant. It formats
those values through the nested member writer. Nonscalar and empty arrays with
one exact declaration list names only. A finite scalar report returns an
error before publishing if the property is dependent, declares an accessor,
lacks a stored field, or has no finite nested representation.

A live ordinary handle uses the same stored-member writer for declared fields
and for its public, nonhidden dynamic fields. The handle mutation owner pins
the object payload and roots the original fields. The dynamic-property owner
reads the definition and stored value from that same payload, including the
empty value published by `addprop`. A conflicting name, missing slot, dependent
property or observable read rejects a finite listing before output. Reports
leave hidden and nonpublic slots unread.

The console checks the original allocation, object generation and retirement
marker at its existing commit boundaries. It releases the GC read guard before
consulting the host or publishing the entry. Replacement or retirement during
host admission rejects a pending listing. A later report can describe a
provably deleted scalar by class name without reading its properties.
Nonscalar ordinary handle arrays list only class-declared names. An array can
contain live and deleted elements of the same retained declaration; the writer
checks each element's observed retirement against the original allocation
before publishing. A false alias flag alone does not prove deletion. Native
graphics and viewer objects remain outside this path. The
[R2026a properties reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/properties.html)
distinguishes scalar dynamic members from class-only arrays; the exact
`details` display order still needs observation.

A canonical 1-by-1 table or timetable reports the public Properties member
through the table metadata owner. Its data columns, row labels and internal
storage are not object properties. This path neither creates legacy defaults
nor reads a column's values. The
[R2026a table reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/table.html)
documents the Properties/variable distinction. Verify the exact MATLAB
`details` output for non-scalar tables and for the TableProperties object
before broadening table coverage.

A staged `parallel.Job` report asks the same admitted issuing service as
`job.State` for one current observation. It uses the ordinary State spelling,
including `"finished"` for a cancelled Job. The finite writer formats that
observation without another query or internal IDs. Refusal or invocation
cancellation leaves the console unchanged. This path does not expose the
full Job property inventory or register `details`.

## Dispatch a report without returning a value

[R2026a documents](https://www.mathworks.com/help/releases/R2026a/matlab/ref/details.html)
one form, `details(A)`, with one input and no output arguments. The links
described for object reports are navigation from the presentation. They
are not returned values, and an ordinary numeric or text report needs no
actions. The staged scalar binding uses the selected Runtime continuation,
borrows the retained argument, and publishes through the ordinary session
console. It rejects missing or excess inputs and all explicit output requests
before rendering. Success returns an empty rooted result sequence with no
placeholder MATLAB value. Finite mode admits the same owned continuation
and text against the original workspace.

The descriptor is staged in the console catalog source and excluded from the
catalog entry table. The Runtime fixture supplies its exact binding directly
to the existing selected dispatcher. `HiddenInternal` controls completion
visibility and is not a registration gate. Public registration will also need
the normal console-command suppression of automatic `ans` output. The
shipping catalog, name resolution and Wasm registration remain unchanged.

Run the focused Runtime tests with
`cargo test --locked -p runmat-runtime --lib builtins::io::disp::render::objects::tests::`.
After registration, use the same saved script in the shipped CLI and the
Browser/Desktop session:

```matlab
visible = evalc('ans = 424242; details("details canary"); assert(isequal(ans, 424242));');
assert(strcmp(visible, sprintf('details canary\n')));
```

Run a second script containing `x = details("must not print");`. Require a
too-many-outputs diagnostic with no report or output variable. The current
Runtime fixture verifies the binding and console, not the public compiler
path or an installed host.

Add the object product witness using a class with a stored property, a
dependent getter, hidden metadata, and overloaded display. Check scalar,
one-element and nonscalar objects, captured console output, and genuine
class/method/event/superclass actions on capable hosts. The finite check must
prove a refused property read leaves no partial report.

## Keep constructor declarations separate from dispatch

The [R2026a `methods` reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/methods.html)
lists public, nonhidden methods. Its example includes the public `MException`
constructor. The [R2026a constructor reference](https://www.mathworks.com/help/releases/R2026a/matlab/matlab_oop/class-constructor-methods.html)
distinguishes explicit constructors from defaults. The display path must keep
the original constructor access and visibility rather than infer them from the
object's existence or the constructor that instantiated it.

The selected class product already receives constructor method facts in
`RegisterClass`. The selected declaration stores them with their declaring
class, and the scalar display layout borrows that record. The ordinary method
maps and receiver call bindings still exclude constructors. Missing visibility
stays unknown, and a class with no constructor declaration does not gain a
synthetic public entry. Static host factories are not language constructors.
If a checked legacy class contains several nonstatic constructor candidates,
its receiver remains usable; the display layout records that it cannot select
one. This change adds no portable field or second registry.

The existing VM fixture checks the protected constructor with true and false
Hidden, verifies that an omitted display record stays unknown, and checks that
a same-named registration cannot change the retained declaration. The scalar
property fixture checks that its layout can borrow a hidden constructor without
exposing it to ordinary method dispatch. Ordering and visibility of implicit
default constructors still need a pinned oracle before the methods link ships.

The staged public-method inventory borrows the effective ordinary declarations
and the explicit constructor from the same sealed receiver. It keeps the
declaring class, method identity, and static/constructor role. A private or
hidden effective declaration cannot expose a same-named ancestor. The inventory
selects verified public, nonhidden rows. The
[R2026a accessor reference](https://www.mathworks.com/help/releases/R2026a/matlab/matlab_oop/property-set-methods.html)
describes `get.Property` and `set.Property` as property hooks that cannot
be called directly. The authored callable section excludes them before
testing method visibility. A missing method visibility flag or ambiguous
constructor contributes no row. The inventory does not establish the
complete MATLAB method list. For example, the
[R2026a class metadata example](https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.metadata.class-class.html)
includes a synthesized default constructor and `empty` even for a value
class. Those rows need their real runtime owners.

Declared events use the same sealed ancestry and effective declaration as
selected listener lookup. The inventory includes an event when it is visible
and has public `ListenAccess`; private `NotifyAccess` does not hide it. A
hidden or restricted effective declaration cannot expose a same-named ancestor.
The [MathWorks events reference](https://www.mathworks.com/help/matlab/ref/events.html)
describes these visibility rules. The available page is R2026b; verify ordering
and intrinsic handle events with the pinned R2026a executable. The inventory
flags handle classes because their intrinsic base lacks retained declarations.
The [R2026a handle reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/handle-class.html)
defines `ObjectBeingDestroyed` with public listen access and private notify
access. The runtime has no canonical event dispatch for this intrinsic
before the destructor and on final-reference retirement. The staged report
does not invent an event row for it.

The test-gated RunMat console report now appends verified public method
declarations and, for handle classes, verified public event declarations.
It sorts the retained names for stable plain text and publishes them in the
same guarded entry as the properties and superclass names. The section
labels describe the evidence available; they are not clickable and do not
claim complete lists. The scalar reader remains the only route that calls
property getters, and the renderer never invokes a method or event to
list it. The focused handle and value fixtures also verify that missing
visibility, hidden and shadowed members, and getters do not appear. This
internal report does not register the language command.

Full presentation still needs actual intrinsic method/event entries, the
selected console link actions, and pinned display observations for arrays
containing deleted handles. The accessor reference describes omitting
properties whose getter errors during ordinary display; compare that rule
against `details` before changing the current selected getter-error behavior.

For symbolic values and function handles, the report uses the existing
display renderer without invoking user code. For resident arrays, it reads
the admitted shape and class from the retained view without downloading the
buffer. An explicit resident array prints as `gpuArray`; an automatically
resident array keeps its numeric class. The `MException` report reads
`identifier`, `message`, `cause`, and `stack` through the same owner as dot
access and `getfield`. It renders the typed stack only when the exception
retains source coordinates; otherwise report preparation fails before any
output is published. Under a finite host policy, the original report
allocation authority admits the aggregate and UTF-16 property results and
the measured console writer publishes the report once. The private diagnostic
error and its operational cause chain stay private. The staged report does
not yet cover `Correction` or the complete built-in method inventory.

The staged `parallel.Pool` report reads `Connected` and `NumWorkers` from one
snapshot of the pool in the selected execution service. These fields share
the ordinary member reader's values and names. The
[R2026a process pool reference](https://www.mathworks.com/help/releases/R2026a/parallel-computing/parallel.processpool.html)
lists additional MATLAB properties that this RunMat pool representation does
not yet expose. The report labels its supported fields and omits RunMat's
execution identifiers. A foreign or replaced pool cannot produce a report.
Other built-in objects still need adapters to their property services.

The staged scalar `parallel.FevalFuture` report reads `NumOutputArguments`,
`State`, and `Read` from one snapshot of the task selected by the `parfeval`
result. It shares the ordinary member reader's property conversions. Reading
the report neither runs the task nor claims its results. A foreign or stale
task cannot publish a report. The label marks the supported fields. The
[R2026a future reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/parallel.future.html)
also specifies timings, callable and argument values, errors, logs, and a
numeric `ID`; this report does not substitute RunMat's execution identifier.
It preserves RunMat's current execution-state spellings, including `failed`
and `cancelled`. It does not cover future arrays or aggregate future subclasses.

The report fixture checks an inherited static declaration, a private
same-name override, a visible explicit constructor, and known display methods.
It also checks that unknown visibility and accessors do not contribute
proven public rows. The R2026a oracle still needs to settle accessor and default
constructor inclusion, constructor name collisions, and list ordering.

This work does not register `details` or render a complete MATLAB-compatible
object report. No builds or tests were run in this source-only lane.

## Preserve canonical compatibility and identity

`SelectedClassProduct::from_bound_units_with_receipts` and
`SelectedDeclarationProduct::admit_local` consume admitted canonical executable
units. `invocation_projection` obtains class data through
`checked_class_instruction` and `prepare_selected_class_projection`. None of
these inputs retains the original normalized class declaration.

The compiler fixture
`selected_display_visibility_survives_class_instruction_projection` projects
public and Hidden versions of the same class into distinct RegisterClass
payloads. It follows nonalphabetical property order into ordinary registration
and a retained selected declaration, checks same-name replacement isolation,
preserves unknown visibility, and rejects malformed positions without changing
the current class. The optional Hidden facts are respectively `Some(false)`
and `Some(true)`. The artifact fixture
`optional_class_visibility_round_trips_and_same_revision_absence_stays_unknown`
covers script and function-registry roundtrips, canonical omission, unknown
visibility despite a same-named registry publication, and differing executable
fingerprints.

The selected foreign interop receipt does not solve this problem. Its authority
covers archived foreign policy, and pure units generally have no such receipt.
Do not attach class display facts to that unrelated capability.

The field parser accepts booleans and decodes omission as unknown. It rejects
explicit null in both interpreter V2 and the executable unit's selected-class
admission path. The latter verifies the envelope but does not reserialize its
nested bytecode, so it needs the field parser to enforce this rule. The existing
declaration-only portable fixture exercises both omission and explicit null in
the actual bytecode component. Interpreter V2 and nested executable units use
the same paired instruction-revision rules below.

Known visibility enters canonical instruction serialization, so existing local
bytecode and function fingerprints distinguish the products automatically.
Canonical component bytes also differ; the executable component's existing
SHA-256 identity therefore changes without a second identity mechanism. Source
and constructor occurrence checks remain required. Older executable-unit readers
can discard unfamiliar instruction fields. New display facts therefore require
bytecode 28 and function registry 20, which those readers reject before decoding
the component. No new facts are emitted with the legacy pair.

### Preserve paired portable revisions

Interpreter V2 accepts four exact bytecode/function-registry pairs: 27/19,
28/20, 33/25, and 34/26. The 27/19 pair requires absent class and method
display records and absent property Hidden and Abstract fields. The later
pairs can carry this evidence; omission means Unknown. The 33/25 and
34/26 pairs carry automatic results for function and dotted statements.
Only 34/26 carries ordered direct superclass lists. The earlier development
pairs 30/22, 31/23, and 32/24 require recompilation. Scripts carry the
bytecode revision; programs carry both revisions.

Fresh compilation normally emits 33/25. A staged class body with direct
superclass lists uses 34/26. The admitted revision is retained as nonserialized
transport provenance in Bytecode/FunctionRegistry and Core's existing imported
contract. It supplies no definition or receiver authority and is excluded from
semantic body fingerprints. Re-encoding preserves an admitted legacy pair or an
omission-only new pair. Every class instruction is checked, including script
bound bodies, nested registry bodies and Core's full compiler inventory before
foreign projections are removed. Core imports each original dependency product
under its own pair and preserves that pair through registry reconstruction and
exact envelope re-emission. The outer executable protocol is unchanged.
Executable worker requests also check the MIR revision; the function-statement
form uses MIR 23 and Native IR 27. Reading an older interpreter artifact does
not grant admission to an older executable-unit or Native IR envelope.

Recompiling an original declaration can supply facts missing from a legacy
artifact; re-encoding cannot recover them. Changing a legacy in-memory product
to contain display facts makes legacy encoding fail. A new runtime is required
to consume 28/20 products. These wire rules do not register or implement
`details`, and no published legacy data is rewritten.

For Runtime retention, bind each occurrence to its exact
selected unit, declaration position/class and source issuance. Attach the receipt
to the product and receiver declaration seal, with no backedge to an executable,
context or registry. A later same-named registry publication must not replace an
older retained constructor's receipt. Retirement/revocation of that exact
definition/source owner must fail projection; defaulting to a new registry class
would cross the ownership boundary. Frozen backing retires with its last product
or receiver alias, without a separate global cache or GC sweep.

The inline property facts are a prerequisite for object display. They do not
form a complete class report. The public route remains gated pending the
remaining class/method declaration facts and shared-renderer implementation.
The focused fixtures have not been run in this no-build lane.
