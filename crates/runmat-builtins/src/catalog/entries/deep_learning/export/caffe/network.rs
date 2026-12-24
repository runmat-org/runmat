//! Pretrained Caffe network call forms and executable catalog fixture.
use crate::{
    catalog::inference::{argument_error, finish_fixed},
    *,
};
use runmat_types::{
    CallInference, CallRequest, ObjectFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

use super::{FILE, IMPORT_CAFFE_LAYERS_CATALOG_ENTRY, INVALID, UNSUPPORTED};

const NAME: &str = "importCaffeNetwork";
const DATA: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "datafile",
    description:
        "Character vector or string scalar naming the Caffe V2 .caffemodel parameter file.",
    ..FILE
};
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "Name,Value",
    ty: BuiltinParamType::NameValuePairs,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Optional InputSize, AverageImage, and Classes controls.",
};
const NETWORK: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "net",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Initialized SeriesNetwork or DAGNetwork with a typed layer column and a classification output.",
};
pub const IMPORT_CAFFE_NETWORK_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "net = importCaffeNetwork(protofile, datafile)",
            inputs: &[FILE, DATA],
            outputs: &[NETWORK],
        },
        BuiltinSignatureDescriptor {
            label: "net = importCaffeNetwork(protofile, datafile, Name=Value)",
            inputs: &[FILE, DATA, OPTIONS],
            outputs: &[NETWORK],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[INVALID, UNSUPPORTED],
};
const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Caffe network import and pretrained publication",
    target: BuiltinDocumentationLinkTarget::Source(
        "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/model/caffe/network.rs",
    ),
};
const REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks Caffe network import and default class labels",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/deeplearning/ref/importcaffenetwork.html",
    ),
};

// V2 NetParameter with one trained InnerProduct: identity weights, zero bias.
const WEIGHTS: &[u8] = &[
    162, 6, 64, 10, 5, 100, 101, 110, 115, 101, 18, 12, 73, 110, 110, 101, 114, 80, 114, 111, 100,
    117, 99, 116, 58, 24, 58, 4, 10, 2, 2, 2, 42, 16, 0, 0, 128, 63, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    128, 63, 58, 15, 58, 3, 10, 1, 2, 42, 8, 0, 0, 0, 0, 0, 0, 0, 0,
];
const DEPLOYMENT: &str = r#"
layer { name:"image" type:"Input" top:"x" input_param { shape { dim:[1,1,1,2] } } }
layer { name:"dense" type:"InnerProduct" bottom:"x" top:"scores" inner_product_param { num_output:2 } }
layer { name:"prob" type:"Softmax" bottom:"scores" top:"prob" }
"#;
const EXAMPLE: BuiltinExample = BuiltinExample {
    id: "classify-with-local-caffe-weights",
    title: "Classify a grayscale observation from two local Caffe files",
    program: "net = importCaffeNetwork('image.prototxt', 'image.caffemodel', 'Classes', [\"low\" \"high\"]);\n[Y,scores] = classify(net,[0 2]);\ndisp(Y);",
    display_output: Some("high"),
    compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::NativeFilesystem,
    fixture: BuiltinExampleFixture::Filesystem(BuiltinFilesystemFixture {
        id: BuiltinExampleFixtureId { local_name: "caffe-binary-and-deployment" },
        root: BuiltinFilesystemRoot::IsolatedWorkspace,
        entries: &[
            BuiltinFilesystemEntry::File {
                relative_path: "image.caffemodel",
                content: BuiltinFixtureContent::Bytes(WEIGHTS),
            },
            BuiltinFilesystemEntry::File {
                relative_path: "image.prototxt",
                content: BuiltinFixtureContent::Utf8(DEPLOYMENT),
            },
        ],
    }),
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(isa(net,'SeriesNetwork')); assert(isa(Y,'categorical')); assert(isequal(size(scores),[1 2])); assert(scores(2)>scores(1));",
    },
};
const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some(NAME),
    slug: Some(NAME),
    summary: "Load a supported pretrained Caffe image classifier.",
    description: "Use `importCaffeNetwork(protofile,datafile)` to read a local Caffe deployment and its trained weights. It returns a SeriesNetwork for a supported chain or a DAGNetwork for a supported branch graph. Use `classify(net,X)` for categorical labels and optional single-precision scores, with one row per observation.",
    keywords: &["deep learning", "Caffe", "model import", "classification", "pretrained weights"],
    related: &["importCaffeLayers", "classify", "imageInputLayer", "fullyConnectedLayer"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Deployment and weights",
            paragraphs: &[
                "Use one TEST-phase grayscale or RGB image input and one terminal channel-wise Softmax on feature data. Supported layers include Convolution, Pooling, ReLU, and bias-enabled non-transposed InnerProduct. A sequential chain can also contain Dropout. RunMat adds a classification output and publishes a typed Layer column.",
                "A branched DAG can join matching data with unit-coefficient Eltwise SUM, or join images of the same height and width on the channel axis with Concat, which becomes a DepthConcatenationLayer. A DAG can also contain Dropout and end in Softmax after global pooling to a 1-by-1 image, as in SqueezeNet. The importer preserves producer connections and the SUM and Concat input order. Caffe layer names such as fire2/squeeze1x1 become fire2-squeeze1x1, because '/' separates a layer from its input port in Connections. Use real host predictors for the imported DAG; the shared MAT format retains its connections and trained layers.",
                "Convolution uses the Caffe NCHW channel axis. The importer keeps stride, dilation, and zero padding. Ungrouped weights use height-by-width-by-input-channel-by-filter. Grouped weights use height-by-width-by-input-channel-per-group-by-filter-per-group-by-group. When bias_term is false, the checkpoint must contain one Weights blob and the host network runs cross-correlation without adding bias.",
                "Pooling maps single-output MAX and AVE to typed 2-D layers, including global windows on the declared image size. Average pooling counts declared zeros in its divisor. It excludes any part of a trailing window past the declared padding. Max pooling reads only real image pixels.",
                "Supply color observations and AverageImage in RGB order. The first Convolution or InnerProduct reads centered color channels in Caffe's BGR order. Later layers use the channel order learned by the model. In an RGB chain, Softmax requires a preceding Convolution or InnerProduct.",
                "The importer reads UTF-8 .prototxt up to 8 MiB and binary Caffe V2 .caffemodel up to 64 MiB from the active filesystem. A bare name searches the current directory and then the MATLAB search path. Every trained layer must have a matching name, type, and parameter shape. The importer preserves stored floating-point parameter words and does not fill missing blobs.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Options",
            paragraphs: &[
                "Use InputSize = [height width], [height width 1], or [height width 3] if the deployment omits its shape. AverageImage must be a real image of the same size with finite values representable in single precision. It enables zero-center normalization. Without AverageImage, the supported input uses no normalization.",
                "Classes assigns a categorical, string, or cell array of character vectors in score-channel order, with one distinct label per channel. The default 'auto' assigns the documented categorical labels 1 through the output count. This profile supports up to 4,096 classes.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Limits",
            paragraphs: &[
                "This profile requires an unmanaged host context. Branched models with multiple inputs or results, Concat on an axis other than channels, nonunit Eltwise coefficients, or Softmax on an image larger than 1-by-1 are outside the profile. The imported DAG does not support GPU execution, training, or differentiation. Spatial convolution and pooling also require host inference in a chain. Bias-free InnerProduct, stochastic or mask-output pooling, source transforms, output losses, and the deprecated ClassNames option remain unsupported. The importer does not read external mean files, install add-ons, or download models.",
            ],
        },
    ],
    examples: &[EXAMPLE],
    example_exemption: None,
    faqs: &[],
    links: &[SOURCE, REFERENCE],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SOURCE],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Trained file import, output labels, and scores",
            location: "crates/runmat-runtime/src/builtins/deep_learning/model/caffe/tests.rs",
        }],
        notes: &[],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub const IMPORT_CAFFE_NETWORK_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: NAME },
    documentation: DOCUMENTATION,
    descriptor: &IMPORT_CAFFE_NETWORK_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            infer as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
        )),
        ..IMPORT_CAFFE_LAYERS_CATALOG_ENTRY.contract
    },
    ..IMPORT_CAFFE_LAYERS_CATALOG_ENTRY
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let args = &request.arguments;
    let mut diagnostics = Vec::new();
    let text = |value: &ValueFact| {
        matches!(
            &value.kind,
            ValueKindFact::Character | ValueKindFact::String | ValueKindFact::Unknown
        )
    };
    let names = entry.descriptor.option_names(2, args.len());
    if names.is_none() {
        diagnostics.push(argument_error(
            "RM-DL-IMPORTCAFFE-NETWORK-ARITY",
            "importCaffeNetwork requires two filenames and complete name-value pairs",
            args.len().saturating_sub(1),
        ));
    }
    for (index, argument) in args.iter().take(2).enumerate() {
        if !text(argument) {
            diagnostics.push(argument_error(
                "RM-DL-IMPORTCAFFE-NETWORK-FILE",
                "the Caffe filenames must be text",
                index,
            ));
        }
    }
    for index in names.into_iter().flatten() {
        if !text(&args[index])
            || request
                .literals
                .literal_string_at(index)
                .is_some_and(|name| {
                    !["InputSize", "AverageImage", "Classes"]
                        .iter()
                        .any(|option| option.eq_ignore_ascii_case(&name))
                })
        {
            diagnostics.push(argument_error(
                "RM-DL-IMPORTCAFFE-NETWORK-OPTION",
                "the supported options are InputSize, AverageImage, and Classes",
                index,
            ));
        }
    }
    let result = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            // The deployment file determines which legacy class is returned.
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
