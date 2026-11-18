# Persist custom settings through the preference host

The existing application preference host now owns a typed custom-settings tree
in addition to flat `getpref` groups. This is a host foundation for `settings`,
not a public `settings` implementation. It does not construct language
`SettingsGroup` or `Setting` objects, fabricate factory values, or store
temporary values in the personal-value document.

## Follow the reference value lifetimes

The [R2026a settings reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/settings.html)
returns the hierarchy's root object. The [R2026a Setting reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.settings.setting.html)
gives temporary values session lifetime and personal values per-user persistence.
ActiveValue chooses temporary, then personal, installation, and factory values.
FactoryValue is read-only, and custom settings cannot specify a factory value.
Setting values cannot contain handle objects, including inside containers.

The accessible [addGroup](https://www.mathworks.com/help/matlab/ref/matlab.settings.settingsgroup.addgroup.html)
and [addSetting](https://www.mathworks.com/help/matlab/ref/matlab.settings.settingsgroup.addsetting.html)
references describe Hidden, ReadOnly and named-path ValidationFcn controls,
duplicate-name errors and method-name collisions. Their R2026a archive pages
were unavailable. The current [clearPersonalValue reference](https://www.mathworks.com/help/matlab/ref/matlab.settings.setting.clearpersonalvalue.html)
requires an existing writable value; the host rejects an absent or read-only
personal value. The current [removeGroup reference](https://www.mathworks.com/help/matlab/ref/matlab.settings.settingsgroup.removegroup.html)
removes descendants too. These method details still need pinned qualification.

## Use the selected application authority

`RuntimePreferenceService::custom_settings` returns a typed host snapshot.
`mutate_custom_settings` adds or removes groups and settings, sets or clears
personal values, and preserves Hidden/ReadOnly metadata. Paths contain exact
name segments rather than dotted strings. Empty names and the six supported
SettingsGroup operation names are rejected. Group and setting names cannot
collide, and a read-only custom setting requires a personal value.

Live receivers must use `mutate_custom_settings_checked`. Its target identifies
the receiver kind, original document incarnation, path and monotonic identity.
The host checks all of these under its original transaction lock before applying
the operation. A setting cannot authorize a group edit or vice versa. Removing
and recreating a node invalidates its old identity; resetting the whole document
invalidates its random incarnation even if the new sequence starts at one. The
selected root can initialize an absent custom tree without inventing a child
identity. Unchecked path operations remain host administration primitives and
must not be used by language receivers.

Native operations use the existing file lock, private stage, final authorization
and definitive commit observer. Browser operations use the existing IndexedDB
read/write transaction and completion observer. Unrelated flat preferences and
application fields are retained by those same owners. The explicitly installed
isolated-memory host applies the transaction to its own document; it does not
claim persistence between application sessions. Other preference hosts return
`SettingsUnavailable` until they implement this authority.

Caller values remain rooted from service-call creation through preparation.
The existing selected durable-value codec validates and encodes them before
commit. The document retains encoded payloads, not runtime handles. Unsupported
values, missing parents, duplicates, read-only writes, schema errors and cancelled
preparation do not publish a candidate. Once native or browser commit has been
authorized, the existing host-owned observer determines its result; cancellation
does not imply rollback.

The optional `custom_settings` document member has its own version 1 schema.
The outer preference document remains V2. Absent data means no custom tree;
explicit null, malformed data and unsupported versions fail rather than reset
the tree. Previous V2 readers preserved unknown application fields, so the new
subsection can round-trip through that shape. The new subsection requires an
incarnation; the earlier unpublished identity-less source format is not accepted.
Each custom node has a persistent monotonic identity; deleting and recreating a
name does not reuse it. These are
internal receiver identities, not extra MATLAB properties. Native and browser
reopen fixtures, isolated transaction checks and an older-reader shape witness
were added to the existing owning suites. They have not been executed here.

## Complete the language and session owners

The public API remains open. Its next coherent source slice needs the following
owners before registration and canonical user examples can claim support:

- Bind real SettingsGroup/Setting receivers to the original preference host and
  session lease. Declare the actual classes and their properties and methods in
  the existing class registry, including global and bound method calls. Do not
  use copied structs or a public path field as authority.
- Add a session-local temporary-value owner to RuntimeContextState. Invocation
  projections share it; a new context or parallel-lab fork does not. Retained
  values must use the existing root/trace mechanism. Never place this overlay
  in a shared preference service or its persisted document.
- Supply factory definitions and installation-write authority from the product
  host. No MATLAB Editor or other product inventory has been invented. Merge
  the custom namespace with that host inventory without name collisions and
  compute ActiveValue rather than keep a stale copy.
- Route receiver mutations through the identity-checked host method, never the
  path-oriented administration primitive. Qualify the public error behavior of
  stale objects after deletion/recreation against the pinned MATLAB runtime.
- Resolve and invoke supported ValidationFcn callbacks through the existing
  callable owner before commit, then revalidate the target identity. Qualify
  nested-group validation inheritance and unsupported anonymous/nested handles.

Finite-managed host transport remains unsupported. The hierarchy, codec and
serialization currently require an unrestricted workspace; no admitted-memory
completion is claimed. Full name-validation rules, missing-value property reads,
object display/introspection, persistence of language receivers, cross-session
receiver transfer and exact R2026a method behavior also remain open. No builtin
or generated catalog/registration file was added by this host checkpoint.
