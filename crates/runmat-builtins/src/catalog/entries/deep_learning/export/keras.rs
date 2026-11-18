//! Legacy Keras architecture import; pretrained HDF5 binding is separate.
use crate::{
    catalog::inference::{argument_error, finish_fixed},
    *,
};
use runmat_types::{
    CallInference, CallRequest, CapabilityRequirement, EffectKind, ExecutionStackRequirement,
    ObjectFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

const NAME: &str = "importKerasLayers";
mod network;
pub use network::{IMPORT_KERAS_NETWORK_CATALOG_ENTRY, IMPORT_KERAS_NETWORK_DESCRIPTOR};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &IMPORT_KERAS_LAYERS_CATALOG_ENTRY,
    &IMPORT_KERAS_NETWORK_CATALOG_ENTRY,
];
const MODEL: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "modelfile",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Local legacy TensorFlow-Keras architecture JSON file.",
};
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "Name,Value",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description:
        "Name-value options, including ImageInputSize, OutputLayerType and ImportWeights=false.",
};
const LAYERS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "layers",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Typed Layer row from a Sequential config, or LayerGraph from a Model config.",
};
const SIGNATURES: &[BuiltinSignatureDescriptor] = &[
    BuiltinSignatureDescriptor {
        label: "layers = importKerasLayers(modelfile)",
        inputs: &[MODEL],
        outputs: &[LAYERS],
    },
    BuiltinSignatureDescriptor {
        label: "layers = importKerasLayers(modelfile,Name,Value)",
        inputs: &[MODEL, OPTIONS],
        outputs: &[LAYERS],
    },
];
pub const IMPORT_KERAS_LAYERS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor { code:"RM.DEEP_LEARNING.INVALID_INPUT", identifier:Some("RunMat:deepLearning:InvalidInput"),
            when:"The legacy JSON or argument data is invalid or exceeds admission bounds.", message:"Keras architecture import received invalid input" },
        BuiltinErrorDescriptor { code:"RM.DEEP_LEARNING.UNSUPPORTED", identifier:Some("RunMat:deepLearning:Unsupported"),
            when:"The model format, version, topology, layer, or selected effect is outside the import profile.", message:"Keras architecture import does not support this model" },
    ],
};
const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Keras model intake and translation",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/model/keras.rs"),
};
const REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks legacy Keras layer import",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/deeplearning/ref/importkeraslayers.html",
    ),
};
const EXAMPLE: BuiltinExample = BuiltinExample {
    id: "keras-json-architecture",
    title: "Import a local feature model and initialize its weights",
    program: r#"layers = importKerasLayers('features.json');
net = dlnetwork(layers);
y = predict(net, [2 3 4]);
disp(y);"#,
    display_output: Some("9  9"),
    compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::NativeFilesystem,
    fixture: BuiltinExampleFixture::Filesystem(BuiltinFilesystemFixture {
        id: BuiltinExampleFixtureId {
            local_name: "keras-json-source",
        },
        root: BuiltinFilesystemRoot::IsolatedWorkspace,
        entries: &[BuiltinFilesystemEntry::File {
            relative_path: "features.json",
            content: BuiltinFixtureContent::Utf8(concat!(
                r#"{"class_name":"Sequential","config":{"name":"features","layers":["#,
                r#"{"class_name":"Dense","config":{"name":"dense","batch_input_shape":[null,3],"#,
                r#""units":2,"kernel_initializer":"ones","bias_initializer":"zeros"}}]},"#,
                r#""backend":"tensorflow","keras_version":"2.2.4"}"#,
            )),
        }],
    }),
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(net.Initialized); assert(isequal(y, [9 9]));",
    },
};
const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some(NAME), slug: Some(NAME),
    summary: "Import supported layers from a legacy Keras JSON architecture.",
    description: "Use `importKerasLayers(modelfile)` to read a versioned TensorFlow-Keras 2 JSON file. A Sequential model returns a typed Layer row. A Model returns a LayerGraph with typed Layers and a Connections table. Pass either result to `dlnetwork` to initialize missing learnables.",
    keywords: &["Keras","TensorFlow","model import","JSON","layers"], related: &["dlnetwork","layerGraph","importONNXLayers"],
    sections: &[
        BuiltinDocumentationSection {heading:"Models and options",paragraphs:&[
            "The supported JSON profile uses the TensorFlow backend and legacy version tags from 2.2 through 2.4.0. It covers feature inputs and channels-last 2-D image inputs, feature Dense, ReLU, ELU, feature Softmax, and default-noise Dropout on chains. Model graphs can join identically shaped inputs with Add. The importer preserves declared input order and requires one input, one terminal result, and a complete forward-ordered graph.",
            "Use ImageInputSize as [height width] or [height width channels] when image dimensions are missing. Values for known dimensions must agree when filling a partial shape. An explicit OutputLayerType of 'classification' or 'regression' appends a typed output layer to a feature-output chain. ImportWeights defaults to false. Learnables stay blank; known zero, one and Glorot-uniform initializers are translated to the shared initializer.",
        ]},
        BuiltinDocumentationSection {heading:"Limits",paragraphs:&[
            "Use a local, nonempty JSON file of at most 2 MiB. Bare names search the current directory and then the MATLAB search path. Managed host budgets, HDF5 files and weights, Keras 3 .keras archives, SavedModel, extra tensor ports, custom objects, training controls such as regularizers, and pixel classification are outside this profile. The importer rejects unrecognized layers instead of inserting placeholders.",
            "The importer never runs Python, downloads a support package, or builds a pretrained network. This profile does not provide GPU execution, training, or differentiation for imported branch graphs.",
        ]},
    ],
    examples: &[EXAMPLE],
    example_exemption: None,
    faqs: &[],
    links: &[SOURCE, REFERENCE],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation:&[SOURCE],
        verification:&[BuiltinEvidenceReference {
            kind:BuiltinEvidenceKind::UnitTest,
            label:"Keras JSON architecture import and canonical host prediction",
            location:"crates/runmat-runtime/src/builtins/deep_learning/model/keras/tests.rs",
        }],
        notes:&["Use importKerasNetwork for the supported JSON and separate legacy HDF5 checkpoint form."],
    },
    introduced:None, status:Some(BuiltinDocumentationStatus::Partial),
};

pub const IMPORT_KERAS_LAYERS_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: NAME },
    category: "deep_learning",
    documentation: DOCUMENTATION,
    descriptor: &IMPORT_KERAS_LAYERS_DESCRIPTOR,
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
    let mut diagnostics = Vec::new();
    if request.arguments.len().is_multiple_of(2) {
        diagnostics.push(argument_error(
            "RM-DL-IMPORTKERAS-ARITY",
            "importKerasLayers requires a filename and complete name-value pairs",
            request.arguments.len().saturating_sub(1),
        ));
    }
    if request.arguments.first().is_some_and(|file| {
        !matches!(
            file.kind,
            ValueKindFact::String | ValueKindFact::Character | ValueKindFact::Unknown
        )
    }) {
        diagnostics.push(argument_error(
            "RM-DL-IMPORTKERAS-FILE",
            "modelfile must be text",
            0,
        ));
    }
    for index in (1..request.arguments.len()).step_by(2) {
        if request
            .literals
            .literal_string_at(index)
            .is_some_and(|name| {
                ![
                    "OutputLayerType",
                    "ImageInputSize",
                    "ImportWeights",
                    "WeightFile",
                ]
                .iter()
                .any(|option| name.eq_ignore_ascii_case(option))
            })
        {
            diagnostics.push(argument_error(
                "RM-DL-IMPORTKERAS-OPTION",
                "unknown Keras import option",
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
        ShapeFact::from(vec![Some(1), None]),
        StorageFact::Opaque,
    );
    finish_fixed(entry, request, result, diagnostics)
}
