//! Live custom-settings receiver contracts. Product inventory remains host-owned.
use crate::*;
use runmat_types::{EffectKind, ExecutionStackRequirement};
mod inference;
pub const SETTINGS_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "settings",
    "Access the live settings root for the selected application host.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "s = settings",
            inputs: &[],
            outputs: &[OBJECT],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: ERRORS,
    },
    false,
    true,
);
pub const ADD_GROUP_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "addGroup",
    "Create a custom settings group and return its live receiver.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "g = addGroup(parent,name,NameValue...)",
            inputs: &[RECEIVER, NAME, OPTIONS],
            outputs: &[OBJECT],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: ERRORS,
    },
    true,
    true,
);
pub const ADD_SETTING_CATALOG_ENTRY: BuiltinCatalogEntry = entry_with_callbacks(
    "addSetting",
    "Create a custom setting with optional personal value and return its live receiver.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "x = addSetting(parent,name,NameValue...)",
            inputs: &[RECEIVER, NAME, OPTIONS],
            outputs: &[OBJECT],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: ERRORS,
    },
    true,
    true,
    true,
);
pub const REMOVE_GROUP_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "removeGroup",
    "Remove a custom group and its descendants, revoking their old receivers.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "removeGroup(parent,name)",
            inputs: &[RECEIVER, NAME],
            outputs: &[],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: ERRORS,
    },
    true,
    true,
);
pub const REMOVE_SETTING_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "removeSetting",
    "Remove a custom setting and revoke its old receiver.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "removeSetting(parent,name)",
            inputs: &[RECEIVER, NAME],
            outputs: &[],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: ERRORS,
    },
    true,
    true,
);
pub const HAS_GROUP_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "hasGroup",
    "Test whether a live group has a child group with the exact name.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "tf = hasGroup(parent,name)",
            inputs: &[RECEIVER, NAME],
            outputs: &[LOGICAL],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: ERRORS,
    },
    false,
    true,
);
pub const HAS_SETTING_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "hasSetting",
    "Test whether a live group has a setting with the exact name.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "tf = hasSetting(parent,name)",
            inputs: &[RECEIVER, NAME],
            outputs: &[LOGICAL],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: ERRORS,
    },
    false,
    true,
);
pub const CLEAR_TEMPORARY_VALUE_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "clearTemporaryValue",
    "Clear an existing writable session temporary value.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "clearTemporaryValue(setting)",
            inputs: &[RECEIVER],
            outputs: &[],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: ERRORS,
    },
    true,
    true,
);
pub const CLEAR_PERSONAL_VALUE_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "clearPersonalValue",
    "Clear an existing writable personal value through the selected host transaction.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "clearPersonalValue(setting)",
            inputs: &[RECEIVER],
            outputs: &[],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: ERRORS,
    },
    true,
    true,
);
pub const CLEAR_INSTALLATION_VALUE_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "clearInstallationValue", "Request installation-value removal; the current host reports unavailable installation authority.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor { label: "clearInstallationValue(setting)", inputs: &[RECEIVER], outputs: &[] }],
        output_mode: BuiltinOutputMode::Fixed, completion_policy: BuiltinCompletionPolicy::Public, errors: ERRORS,
    }, true, false,
);
pub const HAS_ACTIVE_VALUE_CATALOG_ENTRY: BuiltinCatalogEntry = {
    let mut result = entry(
        "hasActiveValue",
        "Test whether a live custom setting has an active value.",
        &BuiltinDescriptor {
            signatures: &[BuiltinSignatureDescriptor {
                label: "tf = hasActiveValue(setting)",
                inputs: &[RECEIVER],
                outputs: &[LOGICAL],
            }],
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: BuiltinCompletionPolicy::Public,
            errors: ERRORS,
        },
        false,
        true,
    );
    result.documentation.introduced = Some("R2024a");
    result.documentation.links = &[BuiltinDocumentationLink {
        label: "MATLAB hasActiveValue",
        target: BuiltinDocumentationLinkTarget::External(
            "https://www.mathworks.com/help/matlab/ref/matlab.settings.setting.hasactivevalue.html",
        ),
    }];
    result.documentation.evidence.notes = &["The current official hasActiveValue reference identifies introduction in R2024a and demonstrates false for a fresh custom setting, then true after assigning PersonalValue. Its R2026a archive page was unavailable; exact pinned qualification remains open. Product factory/installation layers and finite-managed hierarchy transport remain unavailable."];
    result
};
pub const HAS_TEMPORARY_VALUE_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "hasTemporaryValue",
    "Test whether a custom setting has a session temporary value.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "tf = hasTemporaryValue(setting)",
            inputs: &[RECEIVER],
            outputs: &[LOGICAL],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: ERRORS,
    },
    false,
    true,
);
pub const HAS_PERSONAL_VALUE_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "hasPersonalValue",
    "Test whether a custom setting has a persisted personal value.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "tf = hasPersonalValue(setting)",
            inputs: &[RECEIVER],
            outputs: &[LOGICAL],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: ERRORS,
    },
    false,
    true,
);
pub const HAS_INSTALLATION_VALUE_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "hasInstallationValue",
    "Test for an installation value; custom settings currently return false.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "tf = hasInstallationValue(setting)",
            inputs: &[RECEIVER],
            outputs: &[LOGICAL],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: ERRORS,
    },
    false,
    true,
);
pub const HAS_FACTORY_VALUE_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "hasFactoryValue",
    "Test for a factory value; custom settings return false.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "tf = hasFactoryValue(setting)",
            inputs: &[RECEIVER],
            outputs: &[LOGICAL],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: ERRORS,
    },
    false,
    true,
);

const RECEIVER: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "receiver",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description:
        "Live SettingsGroup or Setting issued by this session and selected application host.",
};
const NAME: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "name",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "One exact child name as a nonmissing string scalar or character row vector.",
};
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "NameValue", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Variadic,
    default: None, description: "Hidden logical and a named ValidationFcn; addSetting also accepts ReadOnly logical and PersonalValue. A setting's own validator overrides its group default.",
};
const OBJECT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "object", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required,
    default: None, description: "Live settings receiver; opaque authority cannot be stored in a MAT value or transferred to another session.",
};
const LOGICAL: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "tf",
    ty: BuiltinParamType::LogicalArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Scalar logical indicating whether the child or value layer exists.",
};
const ERRORS: &[BuiltinErrorDescriptor] = &[
    BuiltinErrorDescriptor { code: "RM.SETTINGS.INPUT", identifier: None, when: "Arity, output count, receiver kind, name or option is invalid.", message: "settings: invalid arguments" },
    BuiltinErrorDescriptor { code: "RM.SETTINGS.RECEIVER", identifier: Some("RunMat:settings:Receiver"), when: "The carrier is unissued, invalid, class-replaced, foreign-session or foreign-host.", message: "settings: receiver authority is unavailable" },
    BuiltinErrorDescriptor { code: "RM.SETTINGS.VALIDATOR", identifier: Some("RunMat:settings:ValidationFcn"), when: "Validator authority is unsupported or its compiled signature does not accept one input with no declared outputs.", message: "settings: ValidationFcn requires an eligible named validator" },
    BuiltinErrorDescriptor { code: "RM.SETTINGS.HOST", identifier: Some("RunMat:settings:Host"), when: "The selected hierarchy, node, value or writable authority is absent, revoked or fails preparation/commit.", message: "settings: application settings operation failed" },
];
const AUDIT: BuiltinIntegerAuditDescriptor = BuiltinIntegerAuditDescriptor {
    kind: BuiltinIntegerAuditKind::NotApplicable, canonical_builtin: None,
    notes: "These operations transport values without numeric computation. Eligible host integer values retain their exact class and bits; receiver/name controls are not numeric-coerced.",
};
const EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "custom-session-value", title: "Override a custom value for one session",
    program: "s = settings;\ng = addGroup(s, 'runmatCatalogLiveSettings');\nx = addSetting(g, 'Limit', 'PersonalValue', uint64(7));\nx.TemporaryValue = uint64(9);\nassert(x.ActiveValue == uint64(9));\nassert(hasGroup(s, 'runmatCatalogLiveSettings'));\nassert(hasSetting(g, 'Limit'));\nassert(hasActiveValue(x));\nassert(hasTemporaryValue(x));\nassert(hasPersonalValue(x));\nassert(~hasFactoryValue(x));\nassert(~hasInstallationValue(x));\nclearTemporaryValue(x);\nassert(x.ActiveValue == uint64(7));\nclearPersonalValue(x);\nassert(~hasActiveValue(x));\nremoveSetting(g, 'Limit');\nremoveGroup(s, 'runmatCatalogLiveSettings');",
    display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::ApplicationSettings(BuiltinApplicationSettingsFixture { id: BuiltinExampleFixtureId { local_name: "settings" } }),
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions { source: "assert(~hasGroup(s, 'runmatCatalogLiveSettings'));" },
}];
const fn documentation(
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
                "For custom settings, TemporaryValue overrides PersonalValue. Temporary values belong to the issuing session, remain outside personal persistence, and are shared by its invocation clones. Personal edits do not clear temporary overrides. clearTemporaryValue and clearPersonalValue require an existing writable layer. hasTemporaryValue and hasPersonalValue return scalar logicals.",
                "hasActiveValue returns a scalar logical indicating whether a value is set in the live setting. A new custom setting without a value returns false; a temporary or personal value makes it true. Both hasActiveValue(setting) and setting.hasActiveValue() use the original issued receiver and selected host.",
                "Custom settings cannot define FactoryValue. This host does not provide product factory inventory or installation storage: custom hasFactoryValue and hasInstallationValue return false, absent value properties raise an error, and installation edits fail explicitly. ActiveValue and FactoryValue are read-only.",
                "Eligible host values retain their exact numeric class and shape. Handles, including handles nested in containers, cannot be setting values. Values currently use the existing durable preference codec's supported subset; unsupported representations reject before commit.",
            ] },
            BuiltinDocumentationSection { heading: "Validate proposed setting values", paragraphs: &[
                "addSetting accepts ValidationFcn as a named function handle with an actual selected primary-path or builtin definition. The validator receives one proposed value, requests no outputs, and throws an error to reject it. A supplied PersonalValue is validated before creation; subsequent PersonalValue and TemporaryValue assignments validate before storing. Anonymous, nested, local and unknown-source callbacks are rejected.",
                "Compiled builtin validators must declare no outputs and have a signature accepting one input. Ineligible definitions reject before publication or fresh-session reacquisition; sqrt declares an output, and mustBeGreaterThan requires a second input. Source-function formal declaration checks remain unavailable; source invocation supplies one candidate and requests zero outputs.",
                "addGroup accepts the same ValidationFcn control as a default for its immediate settings without their own validator. Group creation and setting creation without a proposed value do not invoke validation. Inherited callbacks remain owned by their defining group; setting metadata keeps only its own optional definition. Recursive custom-group inheritance requires R2026a qualification: when only a more distant ancestor supplies a default, adding or assigning a descendant setting fails before invoking a callback. An immediate-group or explicit-setting validator remains usable.",
                "Callbacks run outside file and IndexedDB transactions. A failed validator, cancelled invocation or replaced receiver leaves the proposed value uncommitted and does not retry callback effects. Successful validation commits the exact prepared value. Callback effects themselves are not rolled back.",
                "Only the validator's inert name is persisted. On a fresh session's first assignment, the selected host reacquires an actual current primary-source or builtin callable through normal named-call resolution. Unavailable or unsupported selected sources, changed recipes and source-selection conflicts reject before validation. The first selected callable remains frozen for that session and defining node; source versions are not persisted. Clearing a validated setting's temporary or personal layer remains unavailable pending its exact fallback contract, including when its validator is inherited.",
            ] },
            BuiltinDocumentationSection { heading: "Use the original host and session", paragraphs: &[
                "Construction requires an installed hierarchy-capable application preference service and an unrestricted workspace. Finite-managed workspaces reject this route before hierarchy transport or object publication. Native and browser application hosts use their existing atomic settings transaction; isolated-memory embeddings do not claim durable persistence.",
                "Receivers remain tied to their original host, session, document and node identity. Removing and recreating a name revokes old receivers. Class replacement, session retirement, another session or a different selected host cannot reuse their authority. Settings receivers cannot be serialized or transferred to a distributed worker. Display and property-name enumeration do not yet list the live settings hierarchy.",
                "A successful add publishes the exact receiver identity returned by the committing transaction. Once commit is authorized, later cancellation or output-publication failure does not establish rollback. Storage and schema errors remain visible.",
            ] },
        ],
        examples: if supported { EXAMPLES } else { &[] },
        example_exemption: if supported { None } else { Some("Installation mutation requires an installation settings authority, which this host does not provide. Owning receiver tests cover explicit rejection.") },
        faqs: &[], links: &[BuiltinDocumentationLink { label: "MATLAB R2026a settings", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/matlab/ref/settings.html") }, BuiltinDocumentationLink { label: "MATLAB R2026a Setting", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.settings.setting.html") }], media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink { label: "Settings language operations", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/io/repl_fs/preferences/settings.rs") }, BuiltinDocumentationLink { label: "Session-owned receiver issuance", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/context/settings/language.rs") }],
            verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Live receiver property dispatch, exact values, revocation and forged carriers", location: "builtins::io::repl_fs::preferences::settings::tests" }],
            notes: &["R2026a settings and Setting references establish hierarchy and layer precedence. Archived SettingsGroup method pages were unavailable; current official method references inform custom controls pending pinned method qualification."],
        }, introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
    }
}
const fn entry(
    name: &'static str,
    description: &'static str,
    descriptor: &'static BuiltinDescriptor,
    mutates: bool,
    supported: bool,
) -> BuiltinCatalogEntry {
    entry_with_callbacks(name, description, descriptor, mutates, supported, false)
}
const fn entry_with_callbacks(
    name: &'static str,
    description: &'static str,
    descriptor: &'static BuiltinDescriptor,
    mutates: bool,
    supported: bool,
    callbacks: bool,
) -> BuiltinCatalogEntry {
    BuiltinCatalogEntry {
        audience: BuiltinCatalogAudience::Public,
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        identity: BuiltinCatalogIdentity { name },
        category: "io/repl_fs",
        documentation: documentation(name, description, supported),
        descriptor,
        contract: BuiltinContractDeclaration {
            maturity: BuiltinContractMaturity::Incomplete,
            inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
                inference::infer,
            )),
            compatibility: BuiltinCompatibility::Matlab,
            async_behavior: BuiltinAsyncBehavior::MaySuspend,
            purity: if mutates {
                BuiltinPurity::Impure
            } else {
                BuiltinPurity::DeterministicReadOnly
            },
            semantic_kind: BuiltinSemanticKind::General,
            workspace_effect: None,
            environment_effect: None,
            effects: if callbacks {
                &[
                    EffectKind::EnvironmentRead,
                    EffectKind::EnvironmentWrite,
                    EffectKind::HostCallback,
                    EffectKind::MaySuspend,
                    EffectKind::MayThrow,
                    EffectKind::Unknown,
                ]
            } else if mutates {
                &[
                    EffectKind::EnvironmentRead,
                    EffectKind::EnvironmentWrite,
                    EffectKind::MaySuspend,
                    EffectKind::MayThrow,
                ]
            } else {
                &[
                    EffectKind::EnvironmentRead,
                    EffectKind::MaySuspend,
                    EffectKind::MayThrow,
                ]
            },
            capabilities: &[],
        },
        placement: BuiltinPlacementContract {
            preparation: BuiltinOperandPreparation::RuntimeOwned,
            portability: BuiltinPortability::NativeAndWasm,
            accelerator: BuiltinAcceleratorPolicy::Forbidden,
            residency: BuiltinResidencyPolicy::Host,
            fusion: BuiltinFusionPolicy::Boundary,
            distributed: BuiltinDistributedPolicy::Unsupported,
        },
        link: BuiltinLinkContract {
            reachability: BuiltinReachability::Always,
            policy: BuiltinLinkPolicy::PortableRuntime,
            execution_stack: ExecutionStackRequirement::Any,
            artifact_dependencies: &[],
        },
        bindings: &REQUIRED_DEFAULT_BINDING,
        extensions: &[],
        integer_capabilities: &[],
        integer_audit: Some(&AUDIT),
        suppress_auto_output: false,
    }
}
