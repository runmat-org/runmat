//! Admitted TensorFlow 2 SavedModel import forms.
use crate::{
    catalog::inference::{argument_error, finish_fixed},
    *,
};
use runmat_types::{
    CallInference, CallRequest, CapabilityRequirement, EffectKind, ExecutionStackRequirement,
    ObjectFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

const NAME: &str = "importTensorFlowNetwork";
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&IMPORT_TENSOR_FLOW_NETWORK_CATALOG_ENTRY];

const FOLDER: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "modelFolder",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Local TensorFlow 2 SavedModel folder containing saved_model.pb.",
};
const TARGET: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "TargetNetwork",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Use dlnetwork for the serving model without a loss layer.",
};
const OUTPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "OutputLayerType",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Use classification or regression for the legacy DAGNetwork.",
};
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "Name,Value",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Additional Classes, ImageInputSize, Namespace, and Verbose settings.",
};
const NETWORK: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "net",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "An initialized dlnetwork or legacy DAGNetwork.",
};

pub const IMPORT_TENSOR_FLOW_NETWORK_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label:
                "net = importTensorFlowNetwork(modelFolder,TargetNetwork='dlnetwork',Name,Value)",
            inputs: &[FOLDER, TARGET, OPTIONS],
            outputs: &[NETWORK],
        },
        BuiltinSignatureDescriptor {
            label: "net = importTensorFlowNetwork(modelFolder,OutputLayerType=type,Name,Value)",
            inputs: &[FOLDER, OUTPUT, OPTIONS],
            outputs: &[NETWORK],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.DEEP_LEARNING.INVALID_INPUT",
            identifier: Some("RunMat:deepLearning:InvalidInput"),
            when: "The local SavedModel data or import option is invalid or exceeds a size limit.",
            message: "TensorFlow import received invalid input",
        },
        BuiltinErrorDescriptor {
            code: "RM.DEEP_LEARNING.UNSUPPORTED",
            identifier: Some("RunMat:deepLearning:Unsupported"),
            when:
                "The SavedModel format, serving graph, target, or execution setting is unsupported.",
            message: "TensorFlow import does not support this model",
        },
    ],
};

const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "TensorFlow SavedModel intake",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/model/tensorflow.rs"),
};
const REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks TensorFlow network import",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/deeplearning/ref/importtensorflownetwork.html",
    ),
};
const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some(NAME), slug: Some(NAME),
    summary: "Import supported TensorFlow 2 SavedModel feature and image networks.",
    description: "Use `importTensorFlowNetwork(folder, TargetNetwork='dlnetwork')` to import a supported feature or image serving graph. For a legacy DAGNetwork, use `OutputLayerType='classification'` for feature scores or `OutputLayerType='regression'` for numeric feature or spatial responses. The importer preserves the original numeric class of frozen or checkpoint-backed kernels.",
    keywords: &["TensorFlow", "SavedModel", "serving signature", "pretrained", "network import"],
    related: &["dlnetwork", "importKerasNetwork", "importONNXNetwork", "predict", "classify"],
    sections: &[
        BuiltinDocumentationSection { heading: "Choose a network target", paragraphs: &[
            "A dlnetwork has no legacy loss layer and ignores Classes and OutputLayerType. A DAGNetwork needs an explicit output type in the supported profile. Classification uses the supplied Classes or labels 1 through N in score order.",
            "Use ImageInputSize=[height,width] for grayscale or [height,width,channels] when image extents are missing. RunMat uses the shape in the model when it is complete. Image predictions use height, width, channel, batch order.",
            "Each call warns that importTensorFlowNetwork will be removed in a future release, as MATLAB does since R2023b. Verbose defaults to true and prints the import progress lines: Importing the saved model..., Translating the model, this may take a few minutes..., Finished translation. Assembling network... and Import finished. RunMat does not generate custom layer files in Namespace.",
        ]},
        BuiltinDocumentationSection { heading: "Admitted models", paragraphs: &[
            "Supply a local folder with a nonempty saved_model.pb of at most 32 MiB. RunMat selects the TensorFlow 2 serve MetaGraph and its serving_default signature. The signature has one real single or double input and output with dynamic batch.",
            "Feature graphs support Identity, untransposed MatMul, an optional BiasAdd after the dot product, ReLU, and feature Softmax. Image graphs support Identity, ungrouped NHWC Conv2D, an optional BiasAdd after correlation, ReLU, spatial AvgPool and MaxPool, and Softmax across the channels at each pixel. Convolution and pooling accept VALID or SAME padding. Imported AvgPool exposes PaddingValue='mean' and excludes padded positions from the divisor.",
            "Graphs can branch: several operators can read the same tensor. ConcatV2 on the NHWC channel axis (3 or -1) joins image branches of equal height and width, and ConcatV2 on the feature axis (1 or -1) joins flattened feature branches, as a Keras Concatenate after Flatten traces. RunMat imports the concatenation as depthConcatenationLayer and names each connection, with operands on in1, in2 and so on in TensorFlow operand order. A BiasAdd must follow its MatMul or Conv2D before any other operator reads the kernel result.",
            "A supported NHWC image graph can use Keras-style Reshape with a literal [-1,height*width*channels] target to flatten each observation for a feature head. For a legacy image classifier with feature scores, use OutputLayerType='classification' and pass images to classify.",
            "Layer names follow the Keras model: the input layer takes the serving signature's input name (input_1), and each layer takes the Keras layer scope of its operator, so model_1/conv2d_1/Conv2D imports as conv2d_1. The appended legacy output layer is named ClassificationLayer_ or RegressionLayer_ followed by the name of the layer it reads, for example ClassificationLayer_activation_1.",
            "For image-to-image regression, specify OutputLayerType='regression'. The regression layer preserves the network's numeric responses, and predict returns height, width, channel, observation order.",
            "Parameters can be frozen constants or read-only variables with an explicit V2 SaverDef binding to a local single-shard TensorBundle. RunMat reads the selected variables through the saved assignment and RestoreV2 result metadata without running TensorFlow or any restore, assignment, initializer, or asset operation.",
            "Computed reshape targets, other reshapes or transposes, BiasAdd outside a preceding MatMul or Conv2D, global pooling, concatenation on other axes, custom layers generated for unsupported Keras layers (such as GaussianNoise) or for Concatenate, softmax on other axes, grouped convolution, explicit padding, NCHW, pixel classification, saved loss discovery, multiple inputs or outputs, resident execution and managed host budgets remain unsupported.",
        ]},
    ],
    examples: &[],
    example_exemption: Some("The native fixtures construct bounded SavedModel folders and check typed feature and image networks, host prediction, and feature classification."),
    faqs: &[],
    links: &[SOURCE, REFERENCE], media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SOURCE],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "SavedModel signature and exact host inference",
            location: "crates/runmat-runtime/src/builtins/deep_learning/model/tensorflow/tests.rs",
        }],
        notes: &["The supported checkpoint profile requires an uncompressed little-endian v1 TensorBundle and a dependency-free initializer."],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub const IMPORT_TENSOR_FLOW_NETWORK_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: NAME },
    category: "deep_learning",
    documentation: DOCUMENTATION,
    descriptor: &IMPORT_TENSOR_FLOW_NETWORK_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            infer as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::Filesystem,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            EffectKind::EnvironmentRead,
            EffectKind::FilesystemRead,
            EffectKind::UserInterface,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        capabilities: &[CapabilityRequirement::Filesystem],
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
    integer_audit: None,
    suppress_auto_output: false,
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len().is_multiple_of(2) {
        diagnostics.push(argument_error(
            "RM-DL-IMPORTTENSORFLOW-ARITY",
            "importTensorFlowNetwork requires a model folder and complete name-value pairs",
            request.arguments.len().saturating_sub(1),
        ));
    }
    if request.arguments.first().is_some_and(|folder| {
        !matches!(
            folder.kind,
            ValueKindFact::String | ValueKindFact::Character | ValueKindFact::Unknown,
        )
    }) {
        diagnostics.push(argument_error(
            "RM-DL-IMPORTTENSORFLOW-FOLDER",
            "modelFolder must be text",
            0,
        ));
    }
    for index in (1..request.arguments.len()).step_by(2) {
        if request
            .literals
            .literal_string_at(index)
            .is_some_and(|name| {
                ![
                    "TargetNetwork",
                    "OutputLayerType",
                    "Classes",
                    "ImageInputSize",
                    "Namespace",
                    "Verbose",
                ]
                .iter()
                .any(|option| name.eq_ignore_ascii_case(option))
            })
        {
            diagnostics.push(argument_error(
                "RM-DL-IMPORTTENSORFLOW-OPTION",
                "unknown TensorFlow import option",
                index,
            ));
        }
    }
    let result = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: None,
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    );
    finish_fixed(entry, request, result, diagnostics)
}
