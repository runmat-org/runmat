use crate::*;
mod contract;
mod documentation;
mod inference;
#[cfg(test)]
mod tests;
pub use contract::*;
pub const SUPERCLASSES_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "superclasses",
    },
    category: "introspection",
    documentation: documentation::DOCUMENTATION,
    descriptor: &SUPERCLASSES_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::DynamicByDesign,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        purity: BuiltinPurity::DeterministicReadOnly,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[runmat_types::EffectKind::MayThrow],
        capabilities: &[],
    },
    placement: BuiltinPlacementContract {
        preparation: crate::BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Optional,
        residency: BuiltinResidencyPolicy::Host,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::Unsupported,
    },
    link: BuiltinLinkContract {
        reachability: BuiltinReachability::Always,
        policy: BuiltinLinkPolicy::PortableRuntime,
        execution_stack: runmat_types::ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: Some(&SUPERCLASSES_INTEGER_AUDIT),
    suppress_auto_output: false,
};

macro_rules! member_query {
    ($entry:ident, $name:literal, $code:literal, $summary:literal, $signature:literal, $example:literal) => {
        member_query!($entry, $name, $code, $summary, $signature, $example,
            Fixed, "one output", "Inherited members",
            "The result includes inherited public names. An override appears once. Pass an object or the name of a loaded class.");
    };
    ($entry:ident, $name:literal, $code:literal, $summary:literal, $signature:literal, $example:literal,
     $mode:ident, $maximum:literal, $heading:literal, $details:literal $(, $first:expr)?) => {
        pub const $entry: BuiltinCatalogEntry = BuiltinCatalogEntry {
            identity: BuiltinCatalogIdentity { name: $name },
            descriptor: &BuiltinDescriptor {
                signatures: &[BuiltinSignatureDescriptor {
                    label: $signature,
                    inputs: &contract::SUPERCLASSES_INPUTS,
                    outputs: &[$($first,)? BuiltinParamDescriptor {
                        description: "Cell column of names as character vectors.",
                        ..contract::SUPERCLASSES_OUTPUT[0]
                    }],
                }],
                output_mode: BuiltinOutputMode::$mode,
                errors: &[
                    BuiltinErrorDescriptor {
                        code: concat!("RM.", $code, ".TOO_MANY_OUTPUTS"),
                        identifier: Some(concat!("RunMat:", $name, ":TooManyOutputs")),
                        message: concat!($name, ": expected at most ", $maximum),
                        ..contract::SUPERCLASSES_ERROR_OUTPUTS
                    },
                    BuiltinErrorDescriptor {
                        code: concat!("RM.", $code, ".CLASS_INVALID"),
                        identifier: Some(concat!("RunMat:", $name, ":ClassInvalid")),
                        message: concat!($name, ": input must be an object or class name"),
                        ..contract::SUPERCLASSES_ERROR_CLASS_INVALID
                    },
                    BuiltinErrorDescriptor {
                        code: concat!("RM.", $code, ".CLASS_UNKNOWN"),
                        identifier: Some(concat!("RunMat:", $name, ":ClassUnknown")),
                        message: concat!($name, ": class metadata not found"),
                        ..contract::SUPERCLASSES_ERROR_CLASS_UNKNOWN
                    },
                ],
                ..SUPERCLASSES_DESCRIPTOR
            },
            documentation: BuiltinDocumentation {
                title: Some($name),
                slug: Some($name),
                summary: $summary,
                description: $summary,
                keywords: &[$name, "classdef", "introspection"],
                sections: &[BuiltinDocumentationSection {
                    heading: $heading,
                    paragraphs: &[$details],
                }],
                examples: &[BuiltinExample {
                    id: "names",
                    title: "Inspect a class",
                    program: $example,
                    verification: BuiltinExampleVerification::Assertions { source: "assert(iscell(s)); assert(size(s,2)==1);" },
                    ..documentation::DOCUMENTATION.examples[0]
                }],
                faqs: &[],
                ..documentation::DOCUMENTATION
            },
            integer_audit: Some(&BuiltinIntegerAuditDescriptor {
                notes: "The query accepts objects or class names and rejects integer inputs without conversion.",
                ..SUPERCLASSES_INTEGER_AUDIT
            }),
            ..SUPERCLASSES_CATALOG_ENTRY
        };
    };
}

member_query!(
    PROPERTIES_CATALOG_ENTRY,
    "properties",
    "PROPERTIES",
    "List publicly readable properties as a cell column of character vectors.",
    "s = properties(obj_or_class)",
    "s = properties('MException');"
);
member_query!(
    METHODS_CATALOG_ENTRY,
    "methods",
    "METHODS",
    "List public methods as a cell column of character vectors.",
    "s = methods(obj_or_class)",
    "s = methods('MException');"
);

member_query!(
    ENUMERATION_QUERY,
    "enumeration",
    "ENUMERATION",
    "Return enumeration members and their names in declaration order.",
    "[m,s] = enumeration(obj_or_class)",
    "[m,s] = enumeration('matlab.unittest.Scope');",
    ByRequestedOutputCount,
    "two outputs",
    "Member names",
    "Pass an enumeration object or its class name. Each name in the second output identifies the member in the same row of the first output.",
    BuiltinParamDescriptor {
        name: "m",
        description: "Column of enumeration members.",
        ..contract::SUPERCLASSES_OUTPUT[0]
    }
);

pub const ENUMERATION_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    contract: BuiltinContractDeclaration {
        purity: BuiltinPurity::Impure,
        effects: &[
            runmat_types::EffectKind::UserInterface,
            runmat_types::EffectKind::MayThrow,
        ],
        ..ENUMERATION_QUERY.contract
    },
    ..ENUMERATION_QUERY
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &SUPERCLASSES_CATALOG_ENTRY,
    &PROPERTIES_CATALOG_ENTRY,
    &METHODS_CATALOG_ENTRY,
    &ENUMERATION_CATALOG_ENTRY,
];
