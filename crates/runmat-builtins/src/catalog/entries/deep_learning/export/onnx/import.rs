use crate::{
    catalog::inference::{argument_error, finish_fixed},
    *,
};
use runmat_types::{
    standard, CallInference, CallRequest, CapabilityRequirement, EffectKind,
    ExecutionStackRequirement, ObjectFact, ShapeFact, StaticClassIdentity, StorageFact, ValueFact,
    ValueKindFact,
};

const LAYERS: &str = "importONNXLayers";
const NETWORK: &str = "importONNXNetwork";
use standard::LAYER_GRAPH;
const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "ONNX importer and graph admission",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/onnx/import.rs"),
};
const READER: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Bounded ONNX ModelProto decoder",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/onnx/read.rs"),
};
const NETWORK_REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks R2026a ONNX network import options and output mapping",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/importonnxnetwork.html",
    ),
};
const LAYERS_REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks ONNX layer graph and default Classes",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/deeplearning/ref/importonnxlayers.html",
    ),
};
const INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "modelfile",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Path to an ONNX model file in the active filesystem.",
};
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "Name,Value",
    ty: BuiltinParamType::NameValuePairs,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Optional TargetNetwork, InputDataFormats, OutputDataFormats, ImageInputSize, OutputLayerType, GenerateCustomLayers, Namespace, and FoldConstants controls for the supported subset.",
};
const NETWORK_OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    description: "Optional TargetNetwork, InputDataFormats, OutputDataFormats, ImageInputSize, OutputLayerType, Classes, GenerateCustomLayers, Namespace, and FoldConstants controls for the supported subset.",
    ..OPTIONS
};
const OUT_LAYERS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "lgraph",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "LayerGraph containing the imported layers, weights, and connections.",
};
const OUT_NETWORK: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "net",
    description: "Initialized DAGNetwork by default, or a dlnetwork when requested.",
    ..OUT_LAYERS
};
const INVALID: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DEEP_LEARNING.INVALID_INPUT",
    identifier: Some("RunMat:deepLearning:InvalidInput"),
    when: "The file cannot be read, or model structure, tensor geometry, arguments, or output arity are invalid.",
    message: "ONNX import received invalid input",
};
const UNSUPPORTED: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DEEP_LEARNING.UNSUPPORTED",
    identifier: Some("RunMat:deepLearning:Unsupported"),
    when: "The ONNX model requires an unsupported operator, tensor type, graph topology, or import option.",
    message: "ONNX import does not support this model or option",
};

macro_rules! descriptor {
    ($plain:literal, $options:literal, $params:expr, $output:expr) => {
        BuiltinDescriptor {
            signatures: &[
                BuiltinSignatureDescriptor {
                    label: $plain,
                    inputs: &[INPUT],
                    outputs: &[$output],
                },
                BuiltinSignatureDescriptor {
                    label: $options,
                    inputs: &[INPUT, $params],
                    outputs: &[$output],
                },
            ],
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: BuiltinCompletionPolicy::Public,
            errors: &[INVALID, UNSUPPORTED],
        }
    };
}

const LAYERS_DESCRIPTOR: BuiltinDescriptor = descriptor!(
    "lgraph = importONNXLayers(modelfile)",
    "lgraph = importONNXLayers(modelfile, Name=Value)",
    OPTIONS,
    OUT_LAYERS
);
const NETWORK_DESCRIPTOR: BuiltinDescriptor = descriptor!(
    "net = importONNXNetwork(modelfile)",
    "net = importONNXNetwork(modelfile, Name=Value)",
    NETWORK_OPTIONS,
    OUT_NETWORK
);

const LAYERS_EXAMPLE: BuiltinExample = BuiltinExample {
    id: "import-onnx-layers",
    title: "Import a feature network for reuse",
    program: "layers = {featureInputLayer(2); fullyConnectedLayer(1, 'Weights', [2 3], 'Bias', 1)};\nexportONNXNetwork(dlnetwork(layers), 'model.onnx');\ng = importONNXLayers('model.onnx', 'TargetNetwork', 'dlnetwork');\nnet = dlnetwork(g);\ny = predict(net, [1 2]);",
    display_output: Some("9"),
    compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::NativeFilesystem,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(y, 9));" },
};
const NETWORK_EXAMPLE: BuiltinExample = BuiltinExample {
    id: "import-onnx-network",
    title: "Predict with a local ONNX model",
    program: "layers = {featureInputLayer(2); fullyConnectedLayer(1, 'Weights', [2 3], 'Bias', 1)};\nexportONNXNetwork(dlnetwork(layers), 'model.onnx');\nnet = importONNXNetwork('model.onnx', 'TargetNetwork', 'dlnetwork');\ny = predict(net, [1 2]);",
    ..LAYERS_EXAMPLE
};

const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection {
        heading: "Supported models",
        paragraphs: &[
            "Import a local ONNX ModelProto file of at most 64 MiB. This reader supports IR versions 3 through 11 and standard ONNX operator sets 6 through 20. The model must have one data input and one output in an ordered chain. Use rank-two BC for feature data or rank-four BCSS for 2-D images with known channel, height, and width.",
            "Inline FLOAT and DOUBLE weights preserve their numeric class. Initializers can also come from earlier Constant nodes with an inline tensor value. Supported data operators are Gemm with unit alpha and beta and transA=0, rank-two MatMul with constant weights, ReLU, ELU, channel-wise Softmax, and Identity. A constant Add after MatMul becomes the dense layer's bias. Gemm and this Add accept a scalar or one value per output channel.",
            "A tensor can feed several nodes, so graphs can branch and join as in squeezenet fire modules. An Add or Sum of two or more data tensors of equal size becomes an `additionLayer`. A Concat of data tensors along the channel axis (axis 1, or -1 for BC and -3 for BCSS in opset 11 and later) becomes a `depthConcatenationLayer`. Dropout becomes a `dropoutLayer` with the model's ratio (default 0.5), which passes data unchanged at prediction. Every layer must feed another layer or the graph output.",
            "Channel-wise LayerNormalization supports FLOAT input with ONNX opset 17 or later, FLOAT statistics, constant scale, and optional constant bias. The importer maps it to the existing layer normalization kernel.",
            "The imported image input uses height-by-width-by-channel-by-observation data without channel reordering. A Sub of a constant directly after the image input, as exportONNXNetwork writes zerocenter normalization, becomes an Elementwise Affine layer (nnet.onnx.layer.ElementwiseAffineLayer) named after the Sub node, with Scale 1 and the negated constant as Offset (H-by-W-by-C, or 1-by-1-by-C for a 1-by-C-by-1-by-1 constant). The image input layer has no normalization. The layer runs at prediction and passes gradients scaled by Scale. Conv supports inline FLOAT or DOUBLE weights, optional bias, grouping, strides, dilation, and explicit or automatic zero padding. AveragePool and MaxPool support windows without dilation; AveragePool honors count_include_pad. ceil_mode=1 keeps a last partial window unless it starts in the end padding, as Caffe rounds pooling; it requires symmetric padding, and no padding for AveragePool. \
                GlobalAveragePool and GlobalMaxPool span the full image. Spatial Softmax requires opset 13 or later and the channel axis.",
            "Flatten at axis 1 converts each BCSS image to a feature vector in ONNX order: width varies fastest, then height, then channel. The imported layer publishes channel-by-batch features for a following Gemm or MatMul. A rank-four Flatten also accepts axis -3 with opset 11 or later.",
            "Use ImageInputSize=[height width channels] to fill unspecified dimensions of a rank-four BCSS input. A two-element size supplies one channel. Model dimensions take precedence over the option. The importer still requires the file to specify the input rank.",
        ],
    },
    BuiltinDocumentationSection {
        heading: "File names in the squeezenet examples",
        paragraphs: &[
            "The MATLAB examples that export squeezenet write \"squeezeNet.onnx\" and then import \"squeezenet.onnx\". Those names refer to the same file only on a case-insensitive file system, such as the Windows and default macOS file systems. On Linux and in the browser, the import fails with a file-not-found error. Use one spelling in both calls.",
        ],
    },
    BuiltinDocumentationSection {
        heading: "Options and limits",
        paragraphs: &[
            "TargetNetwork defaults to dagnetwork. A BC result selects classification unless you specify OutputLayerType='regression'. This also applies when an image input becomes BC features. InputDataFormats and OutputDataFormats accept a single BC or BCSS format that agrees with the model, or an empty value for inference. Use dlnetwork for an image-shaped output or a network without an added terminal layer. The dlnetwork target ignores OutputLayerType.",
            "For a classification DAGNetwork, importONNXNetwork accepts one label per output score channel as a categorical vector, string vector, or cell vector of character vectors. It preserves label order and supports up to 4,096 output classes. Classes='auto' gives categorical labels 1 through N. The dlnetwork target ignores Classes, and RunMat accepts Classes only for classification when targeting dagnetwork. importONNXLayers does not take the Classes option; its classification layer retains Classes='auto'.",
            "GenerateCustomLayers, Namespace, and FoldConstants are accepted for the supported built-in mapping. Import does not generate custom code or run a general constant-folding engine. Models requiring external tensors, plugins, custom or placeholder layers, local ONNX functions, or sparse or quantized weights raise an error. This profile does not interpret MATLAB-specific output-layer annotations, legacy image-shaped output layers, other flattening axes, fully padded or index-output pooling, or spatial GPU and differentiable execution.",
        ],
    },
];

macro_rules! docs {
    ($name:expr, $summary:expr, $description:expr, $example:expr) => {
        BuiltinDocumentation {
            authority: BuiltinDocumentationAuthority::Catalog,
            title: Some($name), slug: Some($name), summary: $summary, description: $description,
            keywords: &["deep learning", "ONNX", "import", "network", "layer graph"],
            related: &["exportONNXNetwork", "dlnetwork", "layerGraph", "predict"],
            sections: SECTIONS,
            examples: &[$example], example_exemption: None,
            faqs: &[BuiltinDocumentationFaq {
                question: "Does the importer download models, load external weights, or write custom layers?",
                answer: "No. It reads one model file through the active filesystem and creates built-in layers in memory.",
            }],
            links: &[SOURCE, READER, NETWORK_REFERENCE, LAYERS_REFERENCE, BuiltinDocumentationLink {
                label: "exportONNXNetwork", target: BuiltinDocumentationLinkTarget::Builtin("exportONNXNetwork")
            }],
            media: &[],
            evidence: BuiltinDocumentationEvidence {
                implementation: &[SOURCE, READER],
                verification: &[BuiltinEvidenceReference {
                    kind: BuiltinEvidenceKind::UnitTest,
                    label: "Bounded ONNX decoding and executable import round trip",
                    location: "crates/runmat-runtime/src/builtins/deep_learning/onnx/mod.rs",
                }],
                notes: &[],
            },
            introduced: None,
            status: Some(BuiltinDocumentationStatus::Partial),
        }
    };
}

macro_rules! entry {
    ($name:expr, $descriptor:expr, $docs:expr) => {
        BuiltinCatalogEntry {
            audience: BuiltinCatalogAudience::Public,
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            identity: BuiltinCatalogIdentity { name: $name },
            category: "deep_learning",
            documentation: $docs,
            descriptor: &$descriptor,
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
        }
    };
}

pub const IMPORT_ONNX_LAYERS_CATALOG_ENTRY: BuiltinCatalogEntry = entry!(
    LAYERS, LAYERS_DESCRIPTOR, docs!(LAYERS, "Import layers and weights from a supported ONNX file.",
        "Use `importONNXLayers(modelfile)` to read layers, trained weights, and connections into a LayerGraph. Pass the graph to `dlnetwork` for execution.", LAYERS_EXAMPLE)
);
pub const IMPORT_ONNX_NETWORK_CATALOG_ENTRY: BuiltinCatalogEntry = entry!(
    NETWORK, NETWORK_DESCRIPTOR, docs!(NETWORK, "Import and initialize a supported ONNX network.",
        "Use `importONNXNetwork(modelfile)` to create a DAGNetwork, or set `TargetNetwork='dlnetwork'` to create a dlnetwork. Use `predict` to evaluate the imported network.", NETWORK_EXAMPLE)
);

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let args = &request.arguments;
    let mut diagnostics = Vec::new();
    let names = entry.descriptor.option_names(1, args.len());
    if names.is_none() {
        diagnostics.push(argument_error(
            "RM-DL-IMPORTONNX-ARITY",
            "ONNX import requires a filename and complete name-value pairs",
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
            "RM-DL-IMPORTONNX-FILE",
            "filename must be host text",
            0,
        ));
    }
    let mut network_class = Some(standard::DAG_NETWORK);
    for index in names.into_iter().flatten() {
        if !text(&args[index]) {
            diagnostics.push(argument_error(
                "RM-DL-IMPORTONNX-OPTION",
                "option name must be text",
                index,
            ));
        }
        match request.literals.literal_string_at(index) {
            Some(name) if name.eq_ignore_ascii_case("TargetNetwork") => {
                network_class = match request.literals.literal_string_at(index + 1).as_deref() {
                    Some(value) if value.eq_ignore_ascii_case("dlnetwork") => {
                        Some(standard::DL_NETWORK)
                    }
                    Some(value) if value.eq_ignore_ascii_case("dagnetwork") => {
                        Some(standard::DAG_NETWORK)
                    }
                    Some(_) => {
                        diagnostics.push(argument_error(
                            "RM-DL-IMPORTONNX-TARGET",
                            "TargetNetwork must be dlnetwork or dagnetwork",
                            index + 1,
                        ));
                        None
                    }
                    None => None,
                };
            }
            None => network_class = None,
            _ => {}
        }
    }
    let class = if entry.identity.name == LAYERS {
        Some(LAYER_GRAPH)
    } else {
        network_class
    };
    let output = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: class.map(StaticClassIdentity::owned),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    );
    finish_fixed(entry, request, output, diagnostics)
}
