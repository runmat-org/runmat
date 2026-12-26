//! Live custom-settings receiver contracts. Product inventory remains host-owned.
use crate::*;
use runmat_types::{EffectKind, ExecutionStackRequirement};
mod documentation;
mod inference;
mod validators;
pub use validators::{
    MUST_BE_INTEGER_SCALAR_SETTING_CATALOG_ENTRY, MUST_BE_INTEGER_SCALAR_SETTING_ERROR_FAILED,
    MUST_BE_INTEGER_SCALAR_SETTING_ERROR_OUTPUTS, MUST_BE_LOGICAL_SCALAR_SETTING_CATALOG_ENTRY,
    MUST_BE_LOGICAL_SCALAR_SETTING_ERROR_FAILED, MUST_BE_LOGICAL_SCALAR_SETTING_ERROR_OUTPUTS,
    MUST_BE_NUMERIC_SCALAR_SETTING_CATALOG_ENTRY, MUST_BE_NUMERIC_SCALAR_SETTING_ERROR_FAILED,
    MUST_BE_NUMERIC_SCALAR_SETTING_ERROR_OUTPUTS, MUST_BE_STRING_SCALAR_SETTING_CATALOG_ENTRY,
    MUST_BE_STRING_SCALAR_SETTING_ERROR_FAILED, MUST_BE_STRING_SCALAR_SETTING_ERROR_OUTPUTS,
};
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
    "clearInstallationValue",
    "Clear the installation value of a live setting.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "clearInstallationValue(setting)",
            inputs: &[RECEIVER],
            outputs: &[],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: ERRORS,
    },
    true,
    false,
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
    result.documentation.evidence.notes = &["The current official hasActiveValue reference identifies introduction in R2024a and demonstrates false for a fresh custom setting, then true after assigning PersonalValue. Its R2026a archive page was unavailable; exact pinned qualification remains open. Product settings under matlab follow the R2026a matlab.fonts, matlab.general, matlab.commandwindow and matlab.editor settings pages; finite-managed hierarchy transport remains unavailable."];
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
    "Test whether a live setting has an installation value.",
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
    "Test for a factory value; product settings with a documented factory value return true, custom settings false.",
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
    name: "NameValue", ty: BuiltinParamType::NameValuePairs, arity: BuiltinParamArity::Variadic,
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
        documentation: documentation::for_entry(name, description, supported),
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
