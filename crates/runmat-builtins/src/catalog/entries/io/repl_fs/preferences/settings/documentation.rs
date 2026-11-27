//! Reference text and isolated examples for the live settings family.
use crate::*;

const EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "custom-session-value", title: "Override a custom value for one session",
    program: "s = settings;\ng = addGroup(s, 'runmatCatalogLiveSettings');\nx = addSetting(g, 'Limit', 'PersonalValue', uint64(7));\nx.TemporaryValue = uint64(9);\nassert(x.ActiveValue == uint64(9));\nassert(hasGroup(s, 'runmatCatalogLiveSettings'));\nassert(hasSetting(g, 'Limit'));\nassert(hasActiveValue(x));\nassert(hasTemporaryValue(x));\nassert(hasPersonalValue(x));\nassert(~hasFactoryValue(x));\nassert(~hasInstallationValue(x));\nclearTemporaryValue(x);\nassert(x.ActiveValue == uint64(7));\nclearPersonalValue(x);\nassert(~hasActiveValue(x));\nremoveSetting(g, 'Limit');\nremoveGroup(s, 'runmatCatalogLiveSettings');",
    display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::ApplicationSettings(BuiltinApplicationSettingsFixture { id: BuiltinExampleFixtureId { local_name: "settings" } }),
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions { source: "assert(~hasGroup(s, 'runmatCatalogLiveSettings'));" },
}];
pub(super) const fn for_entry(
    name: &'static str,
    description: &'static str,
    supported: bool,
) -> BuiltinDocumentation {
    BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog, title: Some(name), slug: Some(name),
        summary: description, description, keywords: &["settings", "SettingsGroup", "Setting"], related: &["settings"],
        sections: &[
            BuiltinDocumentationSection { heading: "Access live custom settings", paragraphs: &[
                "Use settings to obtain the selected application's root. Add groups and settings with addGroup and addSetting, then access children with dot notation. Group operations and value-layer methods accept either ordinary function syntax or receiver.method(...) syntax.",
                "Names are exact individual segments. Groups and settings share their parent's namespace. Existing names and group-method names cannot be reused. Hidden defaults to false; hidden children remain accessible by exact name. ReadOnly defaults to false; a read-only custom setting requires PersonalValue at creation and rejects subsequent value edits.",
            ] },
            BuiltinDocumentationSection { heading: "Choose a value layer", paragraphs: &[
                "ActiveValue is the first set layer in the order TemporaryValue, PersonalValue, InstallationValue, FactoryValue. Temporary values belong to the issuing session, remain outside personal persistence, and are shared by its invocation clones. Personal edits do not clear temporary overrides. clearTemporaryValue, clearPersonalValue and clearInstallationValue require an existing writable layer. hasTemporaryValue, hasPersonalValue and hasInstallationValue return scalar logicals.",
                "hasActiveValue returns a scalar logical indicating whether a value is set in the live setting. A new custom setting without a value returns false; a temporary, personal or installation value makes it true. Both hasActiveValue(setting) and setting.hasActiveValue() use the original issued receiver and selected host.",
                "InstallationValue applies to every user of one RunMat installation. Native hosts store it in `runmat-installation-settings-v1.json` beside the RunMat executable, so it persists across sessions and is not carried to another installation. Writing it requires write access to that directory; ReadOnly restricts only the personal and temporary layers. A host without an installation document, such as the browser, has no installation values and rejects InstallationValue assignment with `installation settings are not writable in this host`. Removing a custom setting leaves its installation value in the installation document, because other users share that document.",
                "Custom settings cannot define FactoryValue, and RunMat publishes no product factory settings, so hasFactoryValue returns false and FactoryValue has no value. ActiveValue and FactoryValue are read-only. addSetting on the root group is rejected: the reference does not support adding settings directly to the root, so create a group first.",
                "Eligible host values retain their exact numeric class and shape. Handles, including handles nested in containers, cannot be setting values. Values currently use the existing durable preference codec's supported subset; unsupported representations reject before commit.",
            ] },
            BuiltinDocumentationSection { heading: "Validate proposed setting values", paragraphs: &[
                "addSetting accepts ValidationFcn as a named function handle with an actual selected primary-path or builtin definition. The validator receives one proposed value, requests no outputs, and throws an error to reject it. A supplied PersonalValue is validated before creation; subsequent PersonalValue and TemporaryValue assignments validate before storing. Anonymous, nested, local and unknown-source callbacks are rejected.",
                "Compiled builtin validators must declare no outputs and have a signature accepting one input. Ineligible definitions reject before publication or fresh-session reacquisition; sqrt declares an output, and mustBeGreaterThan requires a second input. Source-function formal declaration checks remain unavailable; source invocation supplies one candidate and requests zero outputs.",
                "addGroup accepts the same ValidationFcn control as a default for every setting in the group and its subgroups that has no validator of its own. The nearest group that defines ValidationFcn applies: a subgroup's own validator overrides its ancestors, and a setting's own validator overrides every group. Group creation and setting creation without a proposed value do not invoke validation. Inherited callbacks remain owned by their defining group; setting metadata keeps only its own optional definition.",
                "Callbacks run outside file and IndexedDB transactions. A failed validator, cancelled invocation or replaced receiver leaves the proposed value uncommitted and does not retry callback effects. Successful validation commits the exact prepared value. Callback effects themselves are not rolled back.",
                "Only the validator's inert name is persisted. On a fresh session's first assignment, the selected host reacquires an actual current primary-source or builtin callable through normal named-call resolution. Unavailable or unsupported selected sources, changed recipes and source-selection conflicts reject before validation. The first selected callable remains frozen for that session and defining node; source versions are not persisted. clearTemporaryValue and clearPersonalValue on a validated setting propose no value and invoke no validator; ActiveValue falls back to the next stored layer, which was validated when it was stored.",
            ] },
            BuiltinDocumentationSection { heading: "Use the original host and session", paragraphs: &[
                "Construction requires an installed hierarchy-capable application preference service and an unrestricted workspace. Finite-managed workspaces reject this route before hierarchy transport or object publication. Native and browser application hosts use their existing atomic settings transaction; isolated-memory embeddings do not claim durable persistence.",
                "Receivers remain tied to their original host, session, document and node identity. Removing and recreating a name revokes old receivers. Class replacement, session retirement, another session or a different selected host cannot reuse their authority. Settings receivers cannot be serialized or transferred to a distributed worker.",
                "Displaying a SettingsGroup lists its visible child groups and settings in the order they were created, for example `tool: [1×1 SettingsGroup]` under the header `SettingsGroup 'tool' with properties:`; the root group has no path in its header, and a group without visible children displays `with no properties.`. Displaying a Setting lists ActiveValue, TemporaryValue, PersonalValue, InstallationValue and FactoryValue, showing `<no value>` for an empty layer. Hidden children are left out of the display. `fieldnames` returns the same visible child names for a group and the five value-layer names for a setting.",
                "A successful add publishes the exact receiver identity returned by the committing transaction. Once commit is authorized, later cancellation or output-publication failure does not establish rollback. Storage and schema errors remain visible.",
            ] },
        ],
        examples: if supported { EXAMPLES } else { &[] },
        example_exemption: if supported { None } else { Some("Installation values need an installation settings document, which the catalog example hosts do not install. Engine tests cover installation writes, precedence and persistence.") },
        faqs: &[], links: &[BuiltinDocumentationLink { label: "MATLAB R2026a settings", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/matlab/ref/settings.html") }, BuiltinDocumentationLink { label: "MATLAB R2026a Setting", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.settings.setting.html") }], media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink { label: "Settings language operations", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/io/repl_fs/preferences/settings.rs") }, BuiltinDocumentationLink { label: "Session-owned receiver issuance", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/context/settings/language.rs") }],
            verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Live receiver property dispatch, exact values, revocation and forged carriers", location: "builtins::io::repl_fs::preferences::settings::tests" }],
            notes: &["R2026a settings and Setting references establish hierarchy and layer precedence. Archived SettingsGroup method pages were unavailable; current official method references inform custom controls pending pinned method qualification."],
        }, introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
    }
}
