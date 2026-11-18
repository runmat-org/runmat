//! Native pretrained Keras model call forms.
use crate::{
    catalog::inference::{argument_error, finish_fixed},
    *,
};
use runmat_types::{
    CallInference, CallRequest, CapabilityRequirement, EffectKind, ExecutionStackRequirement,
    ObjectFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

const NAME: &str = "importKerasNetwork";
const FILE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "modelfile",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Local legacy TensorFlow-Keras JSON architecture file.",
};
const WEIGHTS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "WeightFile",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Separate local legacy Keras HDF5 weight file.",
};
const OUTPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "OutputLayerType",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Classification or regression output.",
};
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "Name,Value",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Optional Classes and ImageInputSize settings.",
};
const NETWORK: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "net",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Initialized SeriesNetwork for Sequential or DAGNetwork for Model.",
};
pub const IMPORT_KERAS_NETWORK_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "net = importKerasNetwork(modelfile,WeightFile=weights,OutputLayerType=type,Name,Value)",
        inputs: &[FILE, WEIGHTS, OUTPUT, OPTIONS],
        outputs: &[NETWORK],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.DEEP_LEARNING.INVALID_INPUT", identifier: Some("RunMat:deepLearning:InvalidInput"),
            when: "A file, declared parameter, output layout, or argument is missing, invalid, or outside a size limit.",
            message: "Keras pretrained import received invalid input",
        },
        BuiltinErrorDescriptor {
            code: "RM.DEEP_LEARNING.UNSUPPORTED", identifier: Some("RunMat:deepLearning:Unsupported"),
            when: "A model, archive layout, provider, target, or option is outside the native pretrained profile.",
            message: "Keras pretrained import does not support this model",
        },
    ],
};
const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Keras named checkpoint binding",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/model/keras/network.rs"),
};
const REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks legacy Keras network import",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/deeplearning/ref/importkerasnetwork.html",
    ),
};
const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some(NAME), slug: Some(NAME),
    summary: "Import a legacy Keras JSON model with its trained HDF5 weights.",
    description: "Use `importKerasNetwork('model.json', WeightFile='weights.h5', OutputLayerType='classification')` on a local JSON architecture and separate HDF5 weight file. The result is an initialized SeriesNetwork for Sequential or DAGNetwork for Model.",
    keywords:&["Keras","TensorFlow","HDF5","pretrained","checkpoint"],
    related:&["importKerasLayers","classify","predict","layerGraph"],
    sections:&[
        BuiltinDocumentationSection {heading:"Bind weights and choose output",paragraphs:&[
            "Supply the supported versioned Keras 2 JSON architecture and a legacy weights-only HDF5 archive created with the TensorFlow layout. The importer matches each Dense layer by name to kernel:0 and bias:0. It checks the exact shape and native single or double precision before reading data. An HDF5 kernel's input-by-output row-major words become a MATLAB output-by-input column-major tensor without a numerical conversion.",
            "Use OutputLayerType 'classification' or 'regression'. For classification, Classes accepts a categorical, string, or character-vector cell vector with one distinct class per output feature. The default numbers the classes from 1 through N. Use ImageInputSize to fill missing image dimensions in a supported architecture.",
        ]},
        BuiltinDocumentationSection {heading:"Admitted files",paragraphs:&[
            "The JSON limit is 2 MiB and the HDF5 limit is 64 MiB. Bare filenames search the current folder and then the MATLAB search path. The filesystem must grant a native read path for the archive. Each weight must occupy its own allocated region in that file. Soft and external links, aliased groups, chunked or compressed storage, virtual datasets, external data and variable-length name attributes are rejected.",
            "An HDF5 file that also contains the architecture or loss metadata, split name attributes, Keras 3 archives, SavedModel, pixel classification, arbitrary graphs, and managed host budgets are outside this profile. Branch execution uses real host predictors. Import does not initialize missing checkpoint values or open linked resources.",
        ]},
    ],
    examples:&[],
    example_exemption:Some("The native test fixture writes legacy fixed-byte HDF5 name attributes and verifies exact typed parameters and classification through the public importer."),
    faqs:&[],
    links:&[SOURCE,REFERENCE], media:&[],
    evidence:BuiltinDocumentationEvidence {
        implementation:&[SOURCE],
        verification:&[BuiltinEvidenceReference {kind:BuiltinEvidenceKind::UnitTest,label:"Named local HDF5 binding and real host classification",location:"crates/runmat-runtime/src/builtins/deep_learning/model/keras/tests.rs"}],
        notes:&["Inline HDF5 architecture and the native model-file-only calling form remain unsupported."],
    },
    introduced:None, status:Some(BuiltinDocumentationStatus::Partial),
};

pub const IMPORT_KERAS_NETWORK_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: NAME },
    category: "deep_learning",
    documentation: DOCUMENTATION,
    descriptor: &IMPORT_KERAS_NETWORK_DESCRIPTOR,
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
        portability: BuiltinPortability::NativeOnly,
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
            "RM-DL-IMPORTKERASNETWORK-ARITY",
            "importKerasNetwork requires a filename and complete name-value pairs",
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
            "RM-DL-IMPORTKERASNETWORK-FILE",
            "modelfile must be text",
            0,
        ));
    }
    for index in (1..request.arguments.len()).step_by(2) {
        if request
            .literals
            .literal_string_at(index)
            .is_some_and(|name| {
                !["OutputLayerType", "ImageInputSize", "Classes", "WeightFile"]
                    .iter()
                    .any(|option| name.eq_ignore_ascii_case(option))
            })
        {
            diagnostics.push(argument_error(
                "RM-DL-IMPORTKERASNETWORK-OPTION",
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
        ShapeFact::Scalar,
        StorageFact::Opaque,
    );
    finish_fixed(entry, request, result, diagnostics)
}
