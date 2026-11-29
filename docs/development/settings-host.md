# Persist custom settings through the preference host

The application preference host owns a typed custom-settings tree alongside
flat `getpref` groups. The language `settings` root, group operations and setting
value properties now use live session-issued handles over that tree. Installation values live in a
separate installation-scoped settings document. RunMat publishes no product
factory settings.

## Follow the reference value lifetimes

The [R2026a settings reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/settings.html)
returns the hierarchy's root object. The [R2026a Setting reference](https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.settings.setting.html)
gives temporary values session lifetime and personal values per-user persistence.
ActiveValue chooses temporary, then personal, installation, and factory values.
FactoryValue is read-only, and custom settings cannot specify a factory value.
Setting values cannot contain handle objects, including inside containers.

The current [hasActiveValue reference](https://www.mathworks.com/help/matlab/ref/matlab.settings.setting.hasactivevalue.html)
identifies the method as introduced in R2024a. Its example reports false for a
fresh custom setting without a value, then true after a personal assignment.
The R2026a method page was unavailable, so exact pinned qualification remains
open. Runtime supports ordinary and bound-method syntax through the same live
receiver. Its query checks the existing personal snapshot and session overlay
without copying the selected value into another output. It uses the same
temporary-revision fence as ActiveValue reads. Product factory and installation
layers remain unavailable; the query does not synthesize those values.

The accessible [addGroup](https://www.mathworks.com/help/matlab/ref/matlab.settings.settingsgroup.addgroup.html)
and [addSetting](https://www.mathworks.com/help/matlab/ref/matlab.settings.settingsgroup.addsetting.html)
references describe Hidden, ReadOnly and named-path ValidationFcn controls,
duplicate-name errors and method-name collisions. Their R2026a archive pages
were unavailable, including regional group-reference attempts. The current
custom-group reference establishes default validation and setting-level
precedence. The current [factory-group reference](https://www.mathworks.com/help/matlab/ref/matlab.settings.factorygroup.addgroup.html)
explicitly describes subgroup inheritance and subgroup overrides; its exact
application to custom subgroups at the R2026a pin still needs qualification.
The current [clearPersonalValue reference](https://www.mathworks.com/help/matlab/ref/matlab.settings.setting.clearpersonalvalue.html)
requires an existing writable value; the host rejects an absent or read-only
personal value. The current [removeGroup reference](https://www.mathworks.com/help/matlab/ref/matlab.settings.settingsgroup.removegroup.html)
removes descendants too. These method details still need pinned qualification.

## Use the selected application authority

`RuntimePreferenceService::custom_settings` returns a typed host snapshot.
`mutate_custom_settings` adds or removes groups and settings, sets or clears
unvalidated personal values, and preserves Hidden/ReadOnly metadata. Paths contain exact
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

## Retain the original host and session

`SettingsReceiver` is the opaque Rust owner for a language receiver. It
retains the original selected preference service, a weak issuing-session owner,
and a private receiver identity. Its constructors query the real service; they
cannot create child authority from public path properties. Every operation
checks the original session and selected host. Invocation clones share it;
another session, a parallel-lab fork or a different selected host cannot reuse
it. Mutations use the checked transaction and return its definitive result
without a post-commit cancellation check that could imply rollback.

RuntimeContextState now owns temporary values as original rooted Values. Reads
resolve current host data rather than cached setting-value structs. Temporary
values override personal values for these custom settings, and absent values
remain absent. Personal edits do not clear a temporary override. A revision
fence retries host reads if the temporary overlay changed during I/O, preventing
an old personal value from being combined with a new overlay. A focused fixture
pauses a real host snapshot and exercises that interleaving.

Setting replacement, group removal and document reset revoke stale identities.
Checked removals return exact removed identities from the same committing
transaction, and retire their local temporary roots immediately. Externally
removed nodes are discovered on the next settings observation. Session
resource retirement revokes every receiver and drops all temporary owners.
Replaced/pruned values drop outside the state borrow. Receivers hold the session
weakly, so retaining a receiver does not extend the session's lifetime.

Temporary values currently use the durable codec's supported value subset for
validation, but retain the original rooted Value and never persist its encoding.
This leaves some legal nonpersistent values unqualified. The mutation entry
retains raw input roots before its first poll; temporary assignment requires an
already rooted Value. The owning fixtures cover that GC boundary, separate
session/lab state, byte-for-byte persistence independence, read-only/cancellation
failures, host switches, recreated nodes and resource retirement. They remain
unrun in this source-only lane.

The current receiver read requests a full custom-tree snapshot, and temporary
validation can copy an encoded value before discarding it. These operations
require unrestricted allocation. A selected-node query and nonserializing
validation owner remain performance and allocation follow-ups before claiming
high-frequency or finite-managed support.

## Publish live language receivers

`settings` publishes `Value::HandleObject` through the existing GC object owner.
The target holds only the canonical handle-validity flag. The session's private
issuance table maps the generational GC target to its original SettingsReceiver
and BuiltinClassIssuance. No document incarnation, node ID, path or host pointer
is exposed in mutable object properties or durable value payloads. Existing
handle codec rejection prevents serialization. The registry does not pin its
targets and receivers retain the session weakly; collected generations are
pruned on publication and session retirement clears the issuance table.

The existing class registry declares `matlab.settings.SettingsGroup` and
`matlab.settings.Setting`, with the standard handle carrier and actual method
metadata. The issuer checks selected class authority; source replacement revokes
existing tokens. The canonical object member read/store owners recognize issued
targets before generic stored-property access. Group child reads resolve live
host identities. Setting property reads compute precedence, and temporary and
personal stores use the original session or checked host mutation respectively.
Global and receiver-bound method calls share the same builtin implementation.
An unissued same-named class or GC target grants no settings mutation authority.
Runtime-owned class registration binds a declared known builtin callable
directly, so a same-named user function cannot capture these methods. Ordinary
source-class registration and declarations without a builtin target retain their
existing resolver behavior. The class-registry dispatch fixture covers both
paths and ordinary same-name user calls.

Repeated live lookup reuses a valid issued GC target for the same host and node.
This is a local carrier choice, not a claim that generic `eq`, `isequal`, alias
identity, inherited handle methods or exact stale-object error identifiers have
been qualified against pinned MATLAB. Those exact semantics remain open. A
missing value property currently raises an explicit no-value error; the exact
pinned missing-value read result also needs an oracle. Command-window echo,
`disp` and `display` render settings receivers from the live hierarchy
(`context/settings/language.rs::display_lines`): a group lists its visible
children in name order, a setting lists its five value layers with `<no value>`
for empty layers, and Hidden children are left out. `fieldnames` returns the
same visible names (`property_names`). Children are listed in name order because
the stored hierarchy keeps no creation order.

The checked transaction returns its created identity after definitive commit
observation. `addGroup` and `addSetting` publish that identity directly rather
than reread a path that another writer could have removed and recreated. Output
publication can still fail after a real commit; the error forbids gather replay
and does not imply rollback. Removed-identity receipts also retire only the
matching local temporary roots, including descendant groups and settings.

The language root, six group operations and eight setting-layer methods share
canonical catalog leaves. Module composition owns parent aggregation and
centralized registration. The owning language fixture exercises
real bound-method dispatch, property dispatch, U64 precision, temporary versus
personal precedence, serialization rejection, forged targets, host switches,
class replacement, cancellation, session retirement and the finite fence. These
fixtures are unrun in this source-only lane.

## Validate proposed values before opening the write transaction

`addSetting(...,ValidationFcn=@validateValue)` accepts an actual selected
primary-file or canonical builtin function handle. Source role, file metadata
and counted definition authority come from the existing source issuer; a
matching display name or numeric function ID cannot supply them. Anonymous,
nested, local, unknown-role, unbound and portable-only source handles reject.
Primary lexical carriers must have no captures or lexical environment.

Validator recipe spelling can be a bare function name such as `assert` or
`checkSettingLimit`, or a package name such as `pkg.validateValue`. Constructor,
document validation and reacquisition share the same exact spelling check.
Segments use the compiled language's ASCII identifier shape, including RunMat
underscore starts. Empty dotted segments, whitespace, `@` decoration, paths and
expressions reject without trimming or rebinding. This check does not establish
that a declaration exists or grant executable authority. Source roles and the
original selected definition remain separately checked. The Runtime helper
that classifies a name as dotted is not a validator-recipe admission rule.

Compiled validators use the existing canonical callable descriptor and
zero-output declaration owner. They must declare no outputs and expose a
signature accepting one input. For example, `assert` is eligible; `sqrt`
declares an output, and `mustBeGreaterThan` requires a second input. Invalid
compiled definitions fail before group or setting publication, even without
an initial personal value. Fresh-session recipe reacquisition repeats these
checks before invoking anything. A same-named bound source function keeps its
actual source authority; builtin signature facts never apply to its spelling.
Runtime still lacks a general exact-definition input/output declaration query
for source validators. Source invocation uses one candidate and zero requested
outputs, but formal source-declaration validation remains open.

`addGroup(...,ValidationFcn=@validateValue)` stores a default on the group.
It applies to every setting in the group and its subgroups that lacks its own
validator. The nearest defining group wins: a subgroup validator overrides its
ancestors, and an explicit setting validator overrides every group. Initial
personal values and later personal or temporary assignments use the effective
validator. Creating a group or a setting without a proposed value invokes no
callback. Removing groups or settings does not validate their previous values.
Clearing a temporary or personal value proposes no value, so it invokes no
callback; ActiveValue falls back to the next stored layer, which was validated
when it was stored. Reference: MathWorks "Create Factory Settings for
Toolboxes" (subgroup rule) and `addGroup` (group default).

The same preference-tree owner computes the effective recipe for preparation
and for the locked commit check. It retains the defining node's exact identity
alongside the function name. Descendants keep their own optional definition;
the host never copies an ancestor recipe into their metadata. Session authority
belongs to the defining group or setting. Applicable retained selections are
captured before the first mutation poll, so later namespace publication cannot
retarget an inherited callback. Reentrant ancestor replacement, removal or
recipe changes refuse the proposed edit without replaying callback effects.

The existing RepeatableCallable owner freezes the selected target. Mutation
and temporary-assignment owners capture it before their first poll. A validator
receives one rooted candidate and requests zero outputs. The codec prepares an
exact candidate, and the callback receives a reconstruction of that candidate
with its class and bits preserved. A supplied initial PersonalValue is validated
before creation. Later personal and temporary assignments use the same selected
validator. Creation without a proposed personal value invokes no callback.
This route currently decodes a prepared candidate and retains an exact receipt
copy alongside its mutation; those costs require an unrestricted workspace.

The callback runs without a settings state borrow, preference file lock or
IndexedDB transaction. Its original diagnostic is preserved. A failure,
cancellation or reentrant remove/recreate prevents publication of the proposed
value and never retries callback effects. Previously committed callback effects
are not rolled back.

For personal writes, PreparedSettingsMutation carries the exact encoded
candidate and a successful validation receipt into the existing host. The
receipt is private, inert for execution, and not serializable. The original
transaction checks receiver incarnation, node identity, defining-validator
identity, validator name and exact payload equality before staging the edit.
A raw checked or unchecked
administration write cannot bypass a configured value validator. Temporary
writes compare their retained value with the exact candidate after validation,
then recheck live identity and metadata before replacing the overlay.

The custom-setting document stores optional validation names on settings and
groups. Old group records without that field still decode as having no default.
It stores no callback Value, executable ID, session pointer or definition lease.
Existing identity-bearing v1 settings without this optional field still decode,
and old outer V2 flat fields remain unchanged. The session retains the selected
RepeatableCallable under the original host and receiver identity. Removals,
observed external deletion and session-resource retirement release those owners
outside state borrows.

A fresh session reacquires a persisted name on its first validated assignment.
The canonical named-call observer selects the current semantic definition,
builtin or path source. A selected semantic definition must carry actual
primary-file facts and counted definition authority. A cold path source uses
the original source loader's no-invoke handle route with the exact observed
candidate. An unavailable loader, unsupported selected route or changed
path/class revision rejects the assignment before invoking the callback.
Runtime rechecks the original setting identity and stored recipe after loading.
It never reconstructs executable authority from a serialized function ID.

The first selected callable remains frozen for that session and defining node,
including when names, files or path bindings later change. A concurrent first
selection refuses the conflicting operation; callers can retry explicitly with
the retained selection. Recipe changes reject rather than silently selecting a
different callback. The document retains a name, not a source-version pin;
fresh-session selection uses the current source environment.

The existing settings suite now covers exact U64 callback arguments, zero
outputs, once-only success/failure, original diagnostics, cancellation during
validation, reentrant remove/recreate, pre-poll selection versus later name
publication, unavailable source roles, and pending callback lease retirement.
The existing native and browser reopen fixtures reacquire the real `assert`
validator before their original persistence transactions. The settings fixture
reacquires a different session's counted primary definition and retains it
after namespace replacement. Group fixtures cover explicit-setting precedence,
candidate rejection, exact group-definition receipts and raw-write rejection.
Existing native/browser reopen and callback lease/reentrancy fixtures cover
group defaults alongside setting definitions. The native source-loader fixture
covers exact observed candidates, path/recipe changes, cancellation and failed-selection
lease release. That adapter fixture does not compile an actual source file;
full engine reopen qualification remains required. A focused memory transaction
witness rejects mismatched validator names and encoded candidate receipts.
All of these additions remain unrun in this source-only lane.

## Finish the remaining host and reference contracts

The API remains open for these owners and qualifications:

- Supply product factory definitions once the client names the `matlab.*`
  settings RunMat should publish (the R2026a pages name only
  `matlab.editor.language.matlab.comments.MaxWidth`, an Editor setting RunMat
  has no behaviour for). Merge that inventory with the custom namespace without
  name collisions and compute ActiveValue rather than keep a stale copy.

## Store installation values in the installation document

`RuntimeServicePorts::installation_settings` selects an installation-scoped
settings document. Native Core opens `runmat-installation-settings-v1.json`
beside the running executable; a host can install another document with
`RunMatSession::install_installation_settings` before first execution. Child
sessions inherit the caller's document.

A setting's InstallationValue is the stored value of the setting at the same
group/setting path in that document. Assigning it first validates the candidate
with the setting's effective ValidationFcn, as personal and temporary
assignments do, then creates missing mirror groups and the mirror setting and
writes the value. ReadOnly does not block it, because the reference restricts
only personal and temporary values. `clearInstallationValue` errors when no
installation value is set. Removing a custom setting leaves its installation
value in place, because other users share the document. A host without an
installation document, such as the browser, reports no installation value and
rejects assignment with `installation settings are not writable in this host`.
ActiveValue takes the first set layer in the order temporary, personal,
installation, factory.
- Route receiver mutations through the identity-checked host method, never the
  path-oriented administration primitive. Qualify the public error behavior of
  stale objects after deletion/recreation against the pinned MATLAB runtime.
- Qualify engine-level source reopen and exact R2026a named-handle path/version
  behavior. Registration-time checks of formal callback input/output declarations also
  need a selected source-definition signature owner for source functions.
  Compiled builtin declarations are checked before publication and reacquisition;
  invocation supplies one value and requests zero outputs.

Finite-managed host transport remains unsupported. The hierarchy and codec
require an unrestricted workspace; no admitted-memory completion is claimed.
Full name-validation and option-abbreviation/duplicate rules, missing-value
property reads and exact R2026a method behavior
remain open. The current official method pages now identify R2026b; archived
R2026a SettingsGroup/addGroup/addSetting/hasFactoryValue requests, including the
UK addSetting archive, failed to load during this checkpoint. These current
pages support the implementation; they do not replace a pinned oracle.
The current regional addGroup/addSetting references identify their introduction
as R2019b; the root and Setting class references identify R2018a. Except for
hasActiveValue's documented R2024a introduction, catalog introduction fields
remain unset until each method is pinned.

## Qualify validator calls when clearing a value

The current [clearTemporaryValue](https://www.mathworks.com/help/matlab/ref/matlab.settings.setting.cleartemporaryvalue.html)
and [clearPersonalValue](https://www.mathworks.com/help/matlab/ref/matlab.settings.setting.clearpersonalvalue.html)
references require an existing writable layer and show fallback to a factory
value. They do not describe validator calls, callback arguments or clearing the
last custom value. Their R2026a archive pages were unavailable. These examples
do not establish whether clearing validates the exposed layer, the removed
layer, an empty candidate or no candidate. Runtime therefore retains the
callback-sensitive clear fence and does not synthesize factory authority.

The minimal R2026a oracle uses a named primary-path validator that records each
candidate's value and class and can be switched to throw an identifying error.
Prepare each scenario while it accepts, reset the call log, enable rejection,
then clear the indicated layer. Record the diagnostic, call count and candidates,
remaining layer-presence flags, and ActiveValue or its missing-value result:

- Personal value 11 and temporary value 22: clear temporary to expose personal.
- Temporary value 22 with no lower value: clear temporary to expose no value.
- Personal value 11 and temporary value 22: clear personal while temporary masks it.
- Personal value 11 with no other value: clear personal to expose no value.

Repeat with an immediate-group validator rather than a setting validator. A
separate legitimately installed isolated factory definition must probe factory
fallback, with installation storage absent. Capture successful-clear cases too,
including whether a callback failure leaves the removed layer intact. Until
those observations exist, no callback or value-publication rule is inferred
from the factory-fallback display examples.
