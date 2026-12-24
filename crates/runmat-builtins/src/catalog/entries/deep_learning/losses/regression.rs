//! Regression losses (mse, l1loss, l2loss, huber) and the ctc sequence loss
//! (R2026a dlarray methods).

use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, EffectKind, ExecutionStackRequirement, ValueFact,
};

const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "RunMat regression loss implementation",
    target: BuiltinDocumentationLinkTarget::Source(
        "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/losses/regression.rs",
    ),
};
const EVIDENCE: &[BuiltinEvidenceReference] = &[BuiltinEvidenceReference {
    kind: BuiltinEvidenceKind::IntegrationTest,
    label: "R2026a doc examples and gradients of the regression losses",
    location: "crates/runmat-vm/tests/deep_learning_builtins.rs",
}];

pub const LOSS_INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DEEP_LEARNING.INVALID_INPUT",
    identifier: Some("RunMat:deepLearning:InvalidInput"),
    when: "No dlarray operand, mismatched sizes, a missing DataFormat for unformatted data, invalid weights, mask or option, or more than one output.",
    message: "invalid prediction, target, weighting, or option input",
};

const fn parameter(
    name: &'static str,
    arity: BuiltinParamArity,
    description: &'static str,
) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::Any,
        arity,
        default: None,
        description,
    }
}
const Y: BuiltinParamDescriptor = parameter(
    "Y",
    BuiltinParamArity::Required,
    "Predictions: a formatted or unformatted dlarray, or a numeric array.",
);
const TARGETS: BuiltinParamDescriptor = parameter(
    "targets",
    BuiltinParamArity::Required,
    "Targets the same size as Y.",
);
const WEIGHTS: BuiltinParamDescriptor = parameter(
    "weights",
    BuiltinParamArity::Required,
    "Scalar, full-size, channel or observation weights.",
);
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::NameValuePairs,
    ..parameter(
        "Name,Value",
        BuiltinParamArity::Variadic,
        "Name-value options.",
    )
};
const LOSS: BuiltinParamDescriptor = parameter(
    "loss",
    BuiltinParamArity::Required,
    "Scalar loss, or the unreduced loss the size of Y with Reduction=\"none\".",
);
const PLAIN: &[BuiltinParamDescriptor] = &[Y, TARGETS, OPTIONS];
const WEIGHTED: &[BuiltinParamDescriptor] = &[Y, TARGETS, WEIGHTS, OPTIONS];
const OUTPUT: &[BuiltinParamDescriptor] = &[LOSS];

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_positional(
        entry,
        request,
        ValueFact::unknown(DynamicReason::RuntimeValue),
    )
}

const SHARED_SECTION: &str = "`weights` is a positional third argument: a scalar, an array the size of Y, or a vector along the channel or batch dimension (`WeightsFormat` names its dimensions). `Mask` is a logical, numeric or dlarray array the size of Y whose zeros exclude elements. `Reduction=\"sum\"` (default) returns a scalar `(1/N)*sum(mask.*weights.*loss)`; `Reduction=\"none\"` returns `mask.*weights.*loss` the size of Y. `NormalizationFactor` sets N: \"batch-size\" (default), \"all-elements\", \"mask-included\" (requires Mask) or \"none\". Y must be a formatted dlarray or `DataFormat` must label its dimensions with S, C, B, T and U; at least one of Y and targets is a dlarray. Inside `dlfeval` the loss is traced, so `dlgradient` differentiates it with respect to Y.";

macro_rules! loss_documentation {
    ($constant:ident, $name:literal, $summary:literal, $description:literal, $example_id:literal, $program:literal, $output:literal, $check:literal, $doc_url:literal) => {
        const $constant: BuiltinDocumentation = BuiltinDocumentation {
            authority: BuiltinDocumentationAuthority::Catalog,
            title: Some($name),
            slug: Some($name),
            summary: $summary,
            description: $description,
            keywords: &[$name, "deep learning", "loss", "regression"],
            related: &["dlarray", "crossentropy", "dlgradient"],
            sections: &[BuiltinDocumentationSection {
                heading: "Weights, mask, reduction and formats",
                paragraphs: &[SHARED_SECTION],
            }],
            examples: &[BuiltinExample {
                id: $example_id,
                title: "Compute the loss",
                program: $program,
                display_output: Some($output),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions { source: $check },
            }],
            example_exemption: None,
            faqs: &[],
            links: &[
                SOURCE,
                BuiltinDocumentationLink {
                    label: concat!("MATLAB ", $name, " reference"),
                    target: BuiltinDocumentationLinkTarget::External($doc_url),
                },
            ],
            media: &[],
            evidence: BuiltinDocumentationEvidence {
                implementation: &[SOURCE],
                verification: EVIDENCE,
                notes: &[],
            },
            introduced: None,
            status: Some(BuiltinDocumentationStatus::Stable),
        };
    };
}

loss_documentation!(
    MSE_DOCUMENTATION,
    "mse",
    "Half mean squared error between predictions and targets.",
    "`loss = mse(Y,targets)` returns `sum((Y-targets).^2)/(2*N)`, where N is the number of observations (the size of the batch dimension, or 1 without one). Y must be a formatted dlarray, or `mse(Y,targets,DataFormat=FMT)` labels its dimensions. The result is a scalar dlarray.",
    "half-mse",
    "Y = dlarray([1 2; 3 4],'CB'); loss = mse(Y,[1 0; 1 0]); fprintf('%g\\n', extractdata(loss));",
    "6",
    "assert(isa(loss,'dlarray') && extractdata(loss) == 6);",
    "https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlarray.mse.html"
);
loss_documentation!(
    L1_DOCUMENTATION,
    "l1loss",
    "L1 (absolute error) loss between predictions and targets.",
    "`loss = l1loss(Y,targets)` sums `abs(Y-targets)` and divides by the batch size, which is the mean absolute error. `l1loss(Y,targets,weights)` weights each element, and `l1loss(___,Name=Value)` sets Mask, Reduction, NormalizationFactor, DataFormat and WeightsFormat.",
    "mean-absolute-error",
    "Y = dlarray([1 2; 3 4],'CB'); loss = l1loss(Y,[0 0; 0 0]); fprintf('%g\\n', extractdata(loss));",
    "5",
    "assert(isa(loss,'dlarray') && extractdata(loss) == 5);",
    "https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlarray.l1loss.html"
);
loss_documentation!(
    L2_DOCUMENTATION,
    "l2loss",
    "L2 (squared error) loss between predictions and targets.",
    "`loss = l2loss(Y,targets)` sums `(Y-targets).^2` and divides by the batch size, which is the mean squared error. `l2loss(Y,targets,weights)` weights each element, and `l2loss(___,Name=Value)` sets Mask, Reduction, NormalizationFactor, DataFormat and WeightsFormat.",
    "mean-squared-error",
    "Y = dlarray([1 2; 3 4],'CB'); loss = l2loss(Y,[0 0; 0 0]); fprintf('%g\\n', extractdata(loss));",
    "15",
    "assert(isa(loss,'dlarray') && extractdata(loss) == 15);",
    "https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlarray.l2loss.html"
);
loss_documentation!(
    HUBER_DOCUMENTATION,
    "huber",
    "Huber loss between predictions and targets.",
    "`loss = huber(Y,targets)` uses `0.5*d.^2` where `abs(d) <= delta` and `delta*abs(d) - 0.5*delta^2` elsewhere, with `d = Y-targets` and `delta` the `TransitionPoint` (default 1, the smooth L1 loss), then divides the sum by the batch size. `huber(Y,targets,weights)` weights each element, and `huber(___,Name=Value)` sets TransitionPoint, Mask, Reduction, NormalizationFactor, DataFormat and WeightsFormat.",
    "smooth-l1",
    "Y = dlarray([0.5 3],'CB'); loss = huber(Y,[0 0]); fprintf('%g\\n', extractdata(loss));",
    "1.3125",
    "assert(isa(loss,'dlarray') && abs(extractdata(loss) - 1.3125) < 1e-12);",
    "https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlarray.huber.html"
);

const MSE_SIGNATURES: &[BuiltinSignatureDescriptor] = &[
    BuiltinSignatureDescriptor {
        label: "loss = mse(Y,targets)",
        inputs: &[Y, TARGETS],
        outputs: OUTPUT,
    },
    BuiltinSignatureDescriptor {
        label: "loss = mse(Y,targets,DataFormat=FMT)",
        inputs: PLAIN,
        outputs: OUTPUT,
    },
];
macro_rules! weighted_signatures {
    ($constant:ident, $plain:literal, $weighted:literal) => {
        const $constant: &[BuiltinSignatureDescriptor] = &[
            BuiltinSignatureDescriptor {
                label: $plain,
                inputs: PLAIN,
                outputs: OUTPUT,
            },
            BuiltinSignatureDescriptor {
                label: $weighted,
                inputs: WEIGHTED,
                outputs: OUTPUT,
            },
        ];
    };
}
weighted_signatures!(
    L1_SIGNATURES,
    "loss = l1loss(Y,targets,Name=Value)",
    "loss = l1loss(Y,targets,weights,Name=Value)"
);
weighted_signatures!(
    L2_SIGNATURES,
    "loss = l2loss(Y,targets,Name=Value)",
    "loss = l2loss(Y,targets,weights,Name=Value)"
);
weighted_signatures!(
    HUBER_SIGNATURES,
    "loss = huber(Y,targets,Name=Value)",
    "loss = huber(Y,targets,weights,Name=Value)"
);

macro_rules! loss_entry {
    ($constant:ident, $name:literal, $documentation:expr, $signatures:expr) => {
        pub const $constant: BuiltinCatalogEntry = BuiltinCatalogEntry {
            audience: crate::BuiltinCatalogAudience::Public,
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            identity: BuiltinCatalogIdentity { name: $name },
            category: "deep_learning",
            documentation: $documentation,
            descriptor: &BuiltinDescriptor {
                signatures: $signatures,
                output_mode: BuiltinOutputMode::Fixed,
                completion_policy: BuiltinCompletionPolicy::Public,
                errors: &[LOSS_INVALID_INPUT],
            },
            contract: BuiltinContractDeclaration {
                maturity: BuiltinContractMaturity::Complete,
                inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
                    infer as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
                )),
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
                accelerator: BuiltinAcceleratorPolicy::Optional,
                residency: BuiltinResidencyPolicy::Dynamic,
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
            integer_audit: None,
            suppress_auto_output: false,
        };
    };
}

loss_entry!(MSE_CATALOG_ENTRY, "mse", MSE_DOCUMENTATION, MSE_SIGNATURES);
loss_entry!(
    L1LOSS_CATALOG_ENTRY,
    "l1loss",
    L1_DOCUMENTATION,
    L1_SIGNATURES
);
loss_entry!(
    L2LOSS_CATALOG_ENTRY,
    "l2loss",
    L2_DOCUMENTATION,
    L2_SIGNATURES
);
loss_entry!(
    HUBER_CATALOG_ENTRY,
    "huber",
    HUBER_DOCUMENTATION,
    HUBER_SIGNATURES
);

loss_documentation!(
    CTC_DOCUMENTATION,
    "ctc",
    "Connectionist temporal classification loss between unaligned sequences.",
    "`loss = ctc(Y,targets,YMask,targetsMask)` returns the mean over the observations of `-log p(targets|Y)`, summed over every alignment of the target sequence with blanks and repeats. Y holds softmax probabilities with 'C', 'B' and 'T' dimensions (a formatted dlarray, or `DataFormat=FMT`); targets holds class indices 1..numChannels by observation and time step. `YMask` and `targetsMask` mark the included time steps (the channels of a time step are all ones or all zeros). `BlankIndex` is the blank channel, 1 by default or \"last\". Inside `dlfeval` the loss is traced, so `dlgradient` differentiates it with respect to Y.",
    "single-label",
    "Y = dlarray(reshape([0.5 0.5 0.25 0.75],2,1,2),'CBT'); loss = ctc(Y,2,true(2,1,2),true); fprintf('%.4f\\n', extractdata(loss));",
    "0.1335",
    "assert(abs(extractdata(loss) + log(0.5*0.75 + 0.5*0.75 + 0.5*0.25)) < 1e-12);",
    "https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlarray.ctc.html"
);
const CTC_INPUTS: &[BuiltinParamDescriptor] = &[
    Y,
    TARGETS,
    parameter(
        "YMask",
        BuiltinParamArity::Required,
        "Included elements of Y.",
    ),
    parameter(
        "targetsMask",
        BuiltinParamArity::Required,
        "Included elements of targets.",
    ),
    OPTIONS,
];
const CTC_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "loss = ctc(Y,targets,YMask,targetsMask,Name=Value)",
    inputs: CTC_INPUTS,
    outputs: OUTPUT,
}];
loss_entry!(CTC_CATALOG_ENTRY, "ctc", CTC_DOCUMENTATION, CTC_SIGNATURES);
