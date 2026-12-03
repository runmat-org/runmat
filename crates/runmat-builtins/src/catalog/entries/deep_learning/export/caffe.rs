//! Caffe model import metadata and call admission.
use crate::{
    catalog::inference::{argument_error, finish_fixed},
    *,
};
use runmat_types::{
    CallInference, CallRequest, CapabilityRequirement, DimensionFact, EffectKind,
    ExecutionStackRequirement, ObjectFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

const NAME: &str = "importCaffeLayers";
mod network;
mod squeezenet;
pub use network::{IMPORT_CAFFE_NETWORK_CATALOG_ENTRY, IMPORT_CAFFE_NETWORK_DESCRIPTOR};
pub use squeezenet::{SQUEEZENET_CATALOG_ENTRY, SQUEEZENET_DESCRIPTOR};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &IMPORT_CAFFE_LAYERS_CATALOG_ENTRY,
    &IMPORT_CAFFE_NETWORK_CATALOG_ENTRY,
    &SQUEEZENET_CATALOG_ENTRY,
];
const FILE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "protofile",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Character vector or string scalar naming a Caffe deployment .prototxt file.",
};
const SIZE_KEY: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "'InputSize'",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Supply the image dimensions when the deployment omits them.",
};
const SIZE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "sz",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Positive integer row [height width] or [height width channels].",
};
const LAYERS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "layers",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Typed Layer row for a TEST-phase chain, or LayerGraph for a supported branch.",
};
const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Caffe deployment import",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/model/caffe.rs"),
};
const VERIFIED: BuiltinEvidenceReference = BuiltinEvidenceReference {
    kind: BuiltinEvidenceKind::UnitTest,
    label: "Caffe file import and typed image-layer prediction",
    location: "crates/runmat-runtime/src/builtins/deep_learning/model/caffe/import_tests.rs",
};
const BRANCH_VERIFIED: BuiltinEvidenceReference = BuiltinEvidenceReference {
    kind: BuiltinEvidenceKind::UnitTest,
    label: "Public Caffe LayerGraph import, initialization, and host prediction",
    location: "crates/runmat-runtime/src/builtins/deep_learning/model/caffe/tests.rs",
};
const INVALID: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DEEP_LEARNING.INVALID_INPUT",
    identifier: Some("RunMat:deepLearning:InvalidInput"),
    when: "The file cannot be read or the arguments, deployment structure, or image dimensions are invalid.",
    message: "Caffe import received invalid input",
};
const UNSUPPORTED: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DEEP_LEARNING.UNSUPPORTED",
    identifier: Some("RunMat:deepLearning:Unsupported"),
    when:
        "The deployment requires an unsupported layer, graph, image transform, or execution policy.",
    message: "Caffe import does not support this deployment",
};
pub const IMPORT_CAFFE_LAYERS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "layers = importCaffeLayers(protofile)",
            inputs: &[FILE],
            outputs: &[LAYERS],
        },
        BuiltinSignatureDescriptor {
            label: "layers = importCaffeLayers(protofile, 'InputSize', sz)",
            inputs: &[FILE, SIZE_KEY, SIZE],
            outputs: &[LAYERS],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[INVALID, UNSUPPORTED],
};
const EXAMPLE: BuiltinExample = BuiltinExample {
    id: "import-sequential-caffe-layers",
    title: "Import a local grayscale layer chain",
    program: r#"fid = fopen('image.prototxt', 'w');
fprintf(fid, 'layer { name: "image" type: "Input" top: "x" }\n');
fprintf(fid, 'layer { name: "clamp" type: "ReLU" bottom: "x" top: "y" }\n');
fclose(fid);
layers = importCaffeLayers('image.prototxt', 'InputSize', [2 3]);
disp(size(layers));"#,
    display_output: Some("1  2"),
    compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::NativeFilesystem,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source:
            "assert(isequal(size(layers), [1 2])); assert(isequal(layers(1).InputSize, [2 3]));",
    },
};
const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some(NAME),
    slug: Some(NAME),
    summary: "Read layers or a branched layer graph from a Caffe deployment.",
    description: "Use `importCaffeLayers(protofile)` to read a local Caffe network architecture. Supply InputSize when the deployment omits its dimensions: [height width] or [height width 1] for grayscale, or [height width 3] for RGB. Pass the returned Layer row or LayerGraph to `dlnetwork` to initialize its learnables.",
    keywords: &["deep learning", "Caffe", "prototxt", "image input", "model import"],
    related: &["imageInputLayer", "dropoutLayer", "reluLayer", "softmaxLayer", "dlnetwork"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Supported deployments",
            paragraphs: &[
                "Start with one grayscale or RGB image input. Sequential deployments return a Layer row. A supported branch returns a LayerGraph with a typed Layers column and a Connections table. A branch needs one result and fully wired Eltwise SUM joins with unit coefficients and matching input geometries. The importer preserves the order of SUM inputs in numbered Addition ports.",
                "Supported layers include Convolution, Pooling, ReLU, channel-wise Softmax, and InnerProduct. Dropout is supported in a chain. Convolution supports explicit zero padding, stride, dilation, grouping, and bias_term:false. Each group must contain the same number of input channels and output filters as the other groups. ReLU requires a zero negative slope. InnerProduct requires bias, the channel axis, and the default non-transposed layout.",
                "Pooling accepts single-output MAX and AVE with a local or global window. It preserves the Caffe stride, declared padding, and clipped final windows. Spatial layers run on real host images.",
                "Convolution and InnerProduct return typed layers with empty learnables. The shared network initializer uses the declared image geometry. When bias_term is false, the convolution has no Bias learnable and its Bias property stays empty.",
                "Softmax uses Caffe axis 1 or its negative equivalent (-3 for images, -1 after InnerProduct). If Softmax operates directly on images, supply an explicit channel axis when you run the network. The image layer uses no normalization. Imported Dropout keeps the declared probability and is inactive during prediction.",
                "The importer reads UTF-8 Caffe 1.0 deployment text up to 8 MiB. It selects the TEST phase and preserves layer names and in-place blob connections. A relative or absolute path selects a file directly; a bare filename searches the current directory and then the MATLAB search path.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Limits",
            paragraphs: &[
                "An RGB deployment requires a Convolution or InnerProduct before any Softmax. Import rejects unsupported layers, transforms, stochastic or mask-output pooling, source losses, and conflicting overrides of declared dimensions. A branch can join images on the channel axis with Concat (a DepthConcatenationLayer), contain Dropout, and end in Softmax on a 1-by-1 image after global pooling. Caffe names map '/' to '-'. Branches with multiple inputs or results, Concat on another axis, nonunit SUM coefficients, or Softmax on a larger image are outside the branch profile. Branch prediction uses real host data and does not support training or differentiation.",
                "This profile requires an unmanaged host context. It reads architecture only. Use `importCaffeNetwork` with a checkpoint file for supported trained classifiers and their class metadata.",
            ],
        },
    ],
    examples: &[EXAMPLE],
    example_exemption: None,
    faqs: &[],
    links: &[SOURCE],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SOURCE],
        verification: &[VERIFIED, BRANCH_VERIFIED],
        notes: &[],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub const IMPORT_CAFFE_LAYERS_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: NAME },
    category: "deep_learning",
    documentation: DOCUMENTATION,
    descriptor: &IMPORT_CAFFE_LAYERS_DESCRIPTOR,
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
    let args = &request.arguments;
    let mut diagnostics = Vec::new();
    if !matches!(args.len(), 1 | 3) {
        diagnostics.push(argument_error(
            "RM-DL-IMPORTCAFFE-ARITY",
            "importCaffeLayers requires a filename and optionally 'InputSize', sz",
            args.len().saturating_sub(1),
        ));
    }
    let text = |value: &ValueFact| {
        matches!(
            &value.kind,
            ValueKindFact::Character | ValueKindFact::String | ValueKindFact::Unknown
        )
    };
    if args.first().is_some_and(|value| !text(value)) {
        diagnostics.push(argument_error(
            "RM-DL-IMPORTCAFFE-FILE",
            "protofile must be text",
            0,
        ));
    }
    if args.get(1).is_some_and(|value| !text(value))
        || request
            .literals
            .literal_string_at(1)
            .is_some_and(|name| !name.eq_ignore_ascii_case("InputSize"))
    {
        diagnostics.push(argument_error(
            "RM-DL-IMPORTCAFFE-OPTION",
            "the optional name-value pair must be InputSize",
            1,
        ));
    }
    if args.get(2).is_some_and(|size| {
        !matches!(
            size.kind,
            ValueKindFact::Numeric(_) | ValueKindFact::Unknown
        ) || size.shape.known_dims().is_some_and(|dims| {
            dims.len() != 2
                || dims[0].is_some_and(|extent| extent != 1)
                || dims[1].is_some_and(|extent| !matches!(extent, 2 | 3))
        })
    }) {
        diagnostics.push(argument_error(
            "RM-DL-IMPORTCAFFE-INPUTSIZE",
            "InputSize must be a numeric row [height width] or [height width channels]",
            2,
        ));
    }
    let result = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: None, // The file selects a Layer row or a scalar LayerGraph.
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        ShapeFact::Shaped {
            dims: vec![DimensionFact::Known(1), DimensionFact::Unknown],
        },
        StorageFact::Opaque,
    );
    finish_fixed(entry, request, result, diagnostics)
}
