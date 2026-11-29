//! The four documented `matlab.settings` scalar validators for setting values.
//! They are ordinary zero-output validators, usable as `ValidationFcn` or by
//! direct call.
use crate::*;
use runmat_types::{CallInference, CallRequest, EffectKind, ExecutionStackRequirement};

const VALUE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "A",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Proposed setting value.",
};

const USAGE: &[&str] = &[
    "Pass the validator as ValidationFcn to addSetting or addGroup, for example addSetting(g,\"Enabled\",ValidationFcn=@matlab.settings.mustBeLogicalScalar). Every PersonalValue and TemporaryValue assignment then calls it with the proposed value before the value is stored.",
    "The validator takes exactly one input and returns no output. It returns nothing when the value passes and throws an error when the value fails; the setting keeps its previous value.",
];

macro_rules! settings_validator {
    ($entry:ident, $outputs:ident, $failed:ident, $descriptor:ident, $docs:ident,
     $name:literal, $label:literal, $short:literal, $summary:literal, $rule:literal,
     $example:literal) => {
        pub const $outputs: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
            code: concat!("RM.", $short, ".TOO_MANY_OUTPUTS"),
            identifier: Some(concat!("RunMat:", $name, ":TooManyOutputs")),
            when: "Any output is requested from this zero-output validator.",
            message: concat!($name, ": too many output arguments"),
        };
        pub const $failed: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
            code: concat!("RM.", $short, ".VALIDATION_FAILED"),
            identifier: Some(concat!("RunMat:", $name, ":ValidationFailed")),
            when: $rule,
            message: concat!($name, ": value does not satisfy validator"),
        };
        const $descriptor: BuiltinDescriptor = BuiltinDescriptor {
            signatures: &[BuiltinSignatureDescriptor {
                label: $label,
                inputs: &[VALUE],
                outputs: &[],
            }],
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: BuiltinCompletionPolicy::Public,
            errors: &[
                $outputs,
                BuiltinErrorDescriptor {
                    code: concat!("RM.", $short, ".INVALID_ARGUMENT"),
                    identifier: Some(concat!("RunMat:", $name, ":InvalidArgument")),
                    when: "The call does not supply exactly one input.",
                    message: concat!($name, ": invalid argument"),
                },
                $failed,
            ],
        };
        const $docs: BuiltinDocumentation = documentation(
            $name,
            $summary,
            &[
                BuiltinDocumentationSection {
                    heading: "Validate setting values",
                    paragraphs: USAGE,
                },
                BuiltinDocumentationSection {
                    heading: "Failure rule",
                    paragraphs: &[$rule],
                },
            ],
            &[BuiltinExample {
                id: "setting-validator",
                title: "Validate a value directly",
                program: $example,
                display_output: Some(
                    "No output when validation passes; an error is thrown when validation fails.",
                ),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(passed);",
                },
            }],
        );
        pub const $entry: BuiltinCatalogEntry = entry($name, &$descriptor, $docs);
    };
}

settings_validator!(
    MUST_BE_STRING_SCALAR_SETTING_CATALOG_ENTRY,
    MUST_BE_STRING_SCALAR_SETTING_ERROR_OUTPUTS,
    MUST_BE_STRING_SCALAR_SETTING_ERROR_FAILED,
    STRING_DESCRIPTOR,
    STRING_DOCS,
    "matlab.settings.mustBeStringScalar",
    "matlab.settings.mustBeStringScalar(A)",
    "SETTINGS_MUST_BE_STRING_SCALAR",
    "Validate that a setting value is a string scalar.",
    "A is not a 1-by-1 string array. Character vectors, string arrays with more than one element and other classes fail.",
    "matlab.settings.mustBeStringScalar(\"Apple Hill\");\npassed = true;"
);
settings_validator!(
    MUST_BE_LOGICAL_SCALAR_SETTING_CATALOG_ENTRY,
    MUST_BE_LOGICAL_SCALAR_SETTING_ERROR_OUTPUTS,
    MUST_BE_LOGICAL_SCALAR_SETTING_ERROR_FAILED,
    LOGICAL_DESCRIPTOR,
    LOGICAL_DOCS,
    "matlab.settings.mustBeLogicalScalar",
    "matlab.settings.mustBeLogicalScalar(A)",
    "SETTINGS_MUST_BE_LOGICAL_SCALAR",
    "Validate that a setting value is a logical scalar.",
    "A is not a 1-by-1 logical value. Numeric 0 and 1 fail because their class is not logical.",
    "matlab.settings.mustBeLogicalScalar(true);\npassed = true;"
);
settings_validator!(
    MUST_BE_NUMERIC_SCALAR_SETTING_CATALOG_ENTRY,
    MUST_BE_NUMERIC_SCALAR_SETTING_ERROR_OUTPUTS,
    MUST_BE_NUMERIC_SCALAR_SETTING_ERROR_FAILED,
    NUMERIC_DESCRIPTOR,
    NUMERIC_DOCS,
    "matlab.settings.mustBeNumericScalar",
    "matlab.settings.mustBeNumericScalar(A)",
    "SETTINGS_MUST_BE_NUMERIC_SCALAR",
    "Validate that a setting value is a numeric scalar.",
    "A is not a 1-by-1 value of a numeric class (double, single or an integer class, real or complex). Logical, char and string values fail.",
    "matlab.settings.mustBeNumericScalar(int8(4));\npassed = true;"
);
settings_validator!(
    MUST_BE_INTEGER_SCALAR_SETTING_CATALOG_ENTRY,
    MUST_BE_INTEGER_SCALAR_SETTING_ERROR_OUTPUTS,
    MUST_BE_INTEGER_SCALAR_SETTING_ERROR_FAILED,
    INTEGER_DESCRIPTOR,
    INTEGER_DOCS,
    "matlab.settings.mustBeIntegerScalar",
    "matlab.settings.mustBeIntegerScalar(A)",
    "SETTINGS_MUST_BE_INTEGER_SCALAR",
    "Validate that a setting value is an integer scalar.",
    "A is not a 1-by-1 real numeric value with an integer value. An integer class passes; a double or single passes when it is finite and has no fractional part. Logical, char, NaN, Inf and complex values fail.",
    "matlab.settings.mustBeIntegerScalar(75);\npassed = true;"
);

const fn documentation(
    name: &'static str,
    summary: &'static str,
    sections: &'static [BuiltinDocumentationSection],
    examples: &'static [BuiltinExample],
) -> BuiltinDocumentation {
    BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some(name),
        slug: Some(name),
        summary,
        description: summary,
        keywords: &["settings", "ValidationFcn", "validator"],
        related: &["settings", "addSetting", "addGroup"],
        sections,
        examples,
        example_exemption: None,
        faqs: &[],
        links: &[BuiltinDocumentationLink {
            label: "MATLAB: Create Custom Settings (validation functions)",
            target: BuiltinDocumentationLinkTarget::External(
                "https://www.mathworks.com/help/matlab/matlab_external/create-custom-settings.html",
            ),
        }],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink {
                label: "Implementation",
                target: BuiltinDocumentationLinkTarget::Source(
                    "crates/runmat-runtime/src/builtins/common/validation/settings_scalar.rs",
                ),
            }],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Settings scalar validator tests",
                location: "builtins::common::validation::settings_scalar::tests",
            }],
            notes: &["Contract closed from the MathWorks Create Custom Settings page, which lists these validators and their requirements; no executable MATLAB reference was run."],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
    }
}

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let count = request.arguments.len();
    let diagnostics = if count == 1 {
        vec![]
    } else {
        vec![crate::catalog::inference::argument_error(
            "RM-CATALOG-SETTINGS-VALIDATOR-ARITY",
            "a settings validator takes exactly one value",
            count.saturating_sub(1),
        )]
    };
    crate::catalog::inference::finish_fixed_outputs(entry, request, vec![], diagnostics)
}

const fn entry(
    name: &'static str,
    descriptor: &'static BuiltinDescriptor,
    documentation: BuiltinDocumentation,
) -> BuiltinCatalogEntry {
    BuiltinCatalogEntry {
        audience: BuiltinCatalogAudience::Public,
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        identity: BuiltinCatalogIdentity { name },
        category: "argument-validation",
        documentation,
        descriptor,
        contract: BuiltinContractDeclaration {
            maturity: BuiltinContractMaturity::Complete,
            inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
            compatibility: BuiltinCompatibility::Matlab,
            async_behavior: BuiltinAsyncBehavior::MaySuspend,
            purity: BuiltinPurity::Pure,
            semantic_kind: BuiltinSemanticKind::General,
            workspace_effect: None,
            environment_effect: None,
            effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
            capabilities: &[],
        },
        placement: BuiltinPlacementContract {
            preparation: BuiltinOperandPreparation::RuntimeOwned,
            portability: BuiltinPortability::NativeAndWasm,
            accelerator: BuiltinAcceleratorPolicy::Forbidden,
            residency: BuiltinResidencyPolicy::Host,
            fusion: BuiltinFusionPolicy::Boundary,
            distributed: BuiltinDistributedPolicy::InspectHandles,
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
        integer_audit: None,
        suppress_auto_output: true,
    }
}
