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

The VM compiler's existing class-registration projection now consumes this view.
It emits the same BytecodeClassProperty fields, in the same order, as before.
There is no artifact schema, wire, fingerprint or serialized object change.
The existing HIR declaration fixtures exercise local/external definition order,
hidden/public-get visibility, private-set visibility and borrowed identity.

## Carry an exact receipt to Runtime next

The current executable path still loses facts after the new view:

1. `compiler/core.rs::hir_class_registrations_for_source` has the original class
   declaration and now visits its typed display view.
2. `BytecodeClassProperty` retains property order in a Vec but omits Hidden.
3. RuntimeProperty and SelectedReceiverPropertyDeclaration omit Hidden, and
   their HashMaps do not retain definition order.
4. SelectedReceiverDeclarations is sealed to the issuing constructor definition,
   but cannot reconstruct facts discarded before that seal.

Do not recover missing facts from a current same-named registry class, storage
field order, source-text guesses or an independently reparsed declaration.

A local, non-wire bridge can freeze a separately admitted immutable display
receipt while step 1 still owns the normalized declaration. Attach it to the
same local executable/class-product owner and selected constructor lease used
for SelectedReceiverDeclarations. Check source, class identity and owner at
issuance and receiver projection. The receipt needs ordered names, complete
visibility and abstract-property evidence; it must contain no Values, executable
callbacks, RuntimeContext, registry or backedge to the product it describes.
Quote its names and backing through the existing allocation owner before
publication. Receivers from graph/artifact restoration without that receipt must
remain explicitly unavailable for detailed object display. This option can
support local compiled classes without changing the wire; portable hydration
needs a separate design that proves the same source facts.

## Reuse the display and console owners

`formattedDisplayText` and `disp` already share the renderer under `io/disp`.
Their generic object fallback is not a privacy-aware default object formatter.
Extend that owner after the selected declaration receipt exists. Read only
public nonhidden properties through the canonical receiver/property authority;
do not read arbitrary object storage or call overloaded `disp`, `display` or
`subsref`. Keep dependent-getter failures and cancellation visible.

Nonscalar/empty object arrays need names without scalar value reads. Dynamic
properties need their actual Hidden/GetAccess metadata on the selected scalar
receiver. Deleted handles need the canonical validity owner. Inheritance needs
the exact selected ancestry, not a later registry publication.

Emit completed text through the existing session console owner, with its capture,
diary and selected-context behavior. The current renderer has unbounded String
and Vec workspace, so finite display remains a separate admission requirement.
Do not publish inert documentation or methods/events/superclasses links as
working host capabilities. Plain text may omit hyperlinks when the selected
console does not support them.

No Runtime details dispatch, object rendering, console output or compiled details
witness is claimed here. No builds or tests were run in this source-only lane.

## Selected-class admission requires a bridge decision

The follow-up audit reached an ABI boundary before exact Runtime retention could
be implemented. `SelectedClassProduct::from_bound_units_with_receipts` and
`SelectedDeclarationProduct::admit_local` consume admitted canonical executable
units. `invocation_projection` obtains class data through
`checked_class_instruction` and `prepare_selected_class_projection`. None of
these inputs retains the original normalized class declaration.

The compiler fixture
`selected_display_visibility_cannot_be_reconstructed_from_class_instructions`
projects public and Hidden versions of the same class. Their source views require
opposite visibility decisions, but their RegisterClass payloads are identical.
Whole executable source hashes can differ; those hashes identify source and
cannot supply the missing facts. The fixture establishes why copying from the
current property HashMap cannot implement correct detailed object display.

The selected foreign interop receipt does not solve this problem. Its authority
covers archived foreign policy, and pure units generally have no such receipt.
Do not attach class display facts to that unrelated capability.

Choose one of these explicit producer/consumer extensions before adding Runtime
retention:

1. Extend the canonical class payload and its artifact/graph codec. Carry Hidden,
   abstract-property evidence and class visibility where superclass display needs
   it. Preserve definition order from RegisterClass's property Vec. Legacy
   absence must remain unknown, not silently mean visible. Update source
   occurrence binding, serialization/fingerprint validation and ingress tests
   together. This changes the persisted class representation and requires an
   explicit compatibility decision.
2. Add a compiler-issued local class-display receipt transfer API. Freeze facts
   while the compiler still has its normalized view, then carry them through
   admitted-unit binding, RuntimeBoundExecutableUnit, selected graph/class-product
   construction and class-only products. Verify the same canonical unit and
   selected source issuance at every transfer. A Bytecode-only sidecar cannot
   reach the actual selected-class consumer. Portable restoration without the
   receipt must remain explicitly unsupported for detailed object display.

For either option, use the existing managed allocation owner to quote the exact
metadata backing and text before freezing it. Bind an occurrence to its exact
selected unit, declaration position/class and source issuance. Attach the receipt
to the product and receiver declaration seal, with no backedge to an executable,
context or registry. A later same-named registry publication must not replace an
older retained constructor's receipt. Retirement/revocation of that exact
definition/source owner must fail projection; defaulting to a new registry class
would cross the ownership boundary. Frozen backing retires with its last product
or receiver alias, without a separate global cache or GC sweep.

This checkpoint deliberately adds neither an incomplete Runtime display receipt
nor an empty successful details command. The public route remains gated pending
the selected-unit bridge and shared-renderer implementation. The focused compiler
witness has not been run in this no-build lane.
