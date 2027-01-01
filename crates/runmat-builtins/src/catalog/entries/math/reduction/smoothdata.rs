use crate::*;
pub const SMOOTHDATA_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "smoothdata" },
    category: "math/reduction",
    documentation: DOCUMENTATION,
    descriptor: &SMOOTHDATA_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Pure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            runmat_types::EffectKind::MaySuspend,
            runmat_types::EffectKind::MayThrow,
        ],
        capabilities: &[],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Optional,
        residency: BuiltinResidencyPolicy::Dynamic,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::MaterializeArguments,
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
    integer_audit: None,
    suppress_auto_output: false,
};

const DATA: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "A",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Data to smooth.",
};
const fn control(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Optional,
        default: None,
        description,
    }
}

pub(super) const INPUTS: &[BuiltinParamDescriptor] = &[
    DATA,
    control(
        "dimensionOrMethod",
        "Dimension, moving method, missing-value flag or option name.",
    ),
    control(
        "methodOrOption",
        "Moving method, window, flag, option name or value.",
    ),
    control("windowOrOption", "Window, flag, option name or value."),
    control(
        "missingOrOption",
        "Missing-value flag, option name or value.",
    ),
    control(
        "optionOrValue",
        "SamplePoints, SmoothingFactor, a value or a missing-value flag.",
    ),
    control(
        "remainingOption",
        "Remaining option name, value or missing-value flag.",
    ),
    control("finalValue", "Final option value or missing-value flag."),
];
const SMOOTHDATA_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "[B,winsize] = smoothdata(A,dim,method,window,missingflag,Name,Value)",
        inputs: INPUTS,
        outputs: &[
            BuiltinParamDescriptor {
                name: "B",
                description: "Smoothed array.",
                ..DATA
            },
            BuiltinParamDescriptor {
                name: "winsize",
                description: "Window used.",
                arity: BuiltinParamArity::Optional,
                ..DATA
            },
        ],
    }],
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM.SMOOTHDATA.INVALID_ARGUMENT",
        identifier: Some("RunMat:smoothdata:InvalidArgument"),
        when: "Invalid smoothing controls.",
        message: "smoothdata: invalid argument",
    }],
};
const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("smoothdata"),
    slug: Some("smoothdata"),
    summary: "Smooth numeric arrays with a moving window.",
    description: "Use smoothdata(A,'movmean',k) or smoothdata(A,'movmedian',k) to smooth along the first nonsingleton dimension.",
    keywords: &["smoothdata", "smoothing"],
    related: &["movmean", "movmedian"],
    sections: &[BuiltinDocumentationSection {
        heading: "Window selection",
        paragraphs: &[
            "The default window estimates energy attenuation from the data. Specify a window to reproduce a particular width across implementations. Missing entries are omitted by default.",
        ],
    }],
    examples: &[BuiltinExample {
        id: "smooth",
        title: "Smooth a short sequence",
        program: "B = smoothdata([1 2 6 4 5],'movmean',3);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(B,[1.5 3 4 5 4.5]));",
        },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Window selection",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/reduction/moving/smoothdata.rs"),
        }],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Row smoothing",
            location: "crates/runmat-runtime/src/builtins/math/reduction/moving.rs",
        }],
        notes: &[],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Stable),
};
mod inference;
use inference::infer;
#[cfg(test)]
mod tests;

pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] = &[&SMOOTHDATA_CATALOG_ENTRY];
