//! `squeezenet`: the installed pretrained SqueezeNet v1.1 classifier.
use crate::{
    catalog::inference::{argument_error, finish_fixed},
    *,
};
use runmat_types::{
    CallInference, CallRequest, ObjectFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

use super::IMPORT_CAFFE_LAYERS_CATALOG_ENTRY;

const NAME: &str = "squeezenet";
const OPTIONS: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "Weights",
        ty: BuiltinParamType::PropertyName,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "The Weights option name.",
    },
    BuiltinParamDescriptor {
        name: "weightsValue",
        ty: BuiltinParamType::StringScalar,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Pretrained weights ('imagenet').",
    },
];
const NETWORK: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "net",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Initialized DAGNetwork: 227-by-227-by-3 image input, 1000 ImageNet classes.",
};
const NOT_INSTALLED: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.SQUEEZENET.MODEL_NOT_INSTALLED",
    identifier: Some("RunMat:squeezenet:ModelNotInstalled"),
    when: "The model files are not in the model folder; run `runmat models install squeezenet`.",
    message: "squeezenet: squeezenet is not installed",
};
const INVALID_MODEL: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.SQUEEZENET.INVALID_MODEL",
    identifier: Some("RunMat:squeezenet:InvalidModel"),
    when: "An installed file has the wrong length or the class list is not 1000 distinct names.",
    message: "squeezenet: the installed model is not usable",
};
const INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.SQUEEZENET.INVALID_INPUT",
    identifier: Some("RunMat:squeezenet:InvalidInput"),
    when: "An option other than Weights, or a Weights value other than 'imagenet' or 'none'.",
    message: "squeezenet: invalid input",
};
const UNSUPPORTED: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.SQUEEZENET.UNSUPPORTED",
    identifier: Some("RunMat:squeezenet:Unsupported"),
    when: "Weights 'none' (an untrained layer graph).",
    message: "squeezenet: unsupported option",
};
pub const SQUEEZENET_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "net = squeezenet",
            inputs: &[],
            outputs: &[NETWORK],
        },
        BuiltinSignatureDescriptor {
            label: "net = squeezenet('Weights','imagenet')",
            inputs: &OPTIONS,
            outputs: &[NETWORK],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[NOT_INSTALLED, INVALID_MODEL, INVALID_INPUT, UNSUPPORTED],
};
const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "squeezenet from the installed Caffe files",
    target: BuiltinDocumentationLinkTarget::Source(
        "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/model/caffe/squeezenet.rs",
    ),
};
const REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks squeezenet",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/deeplearning/ref/squeezenet.html",
    ),
};
const AUTHORS: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "SqueezeNet v1.1 Caffe release (BSD-2-Clause)",
    target: BuiltinDocumentationLinkTarget::External(
        "https://github.com/forresti/SqueezeNet/tree/51147dc0681638c28aad593b9e923f3500117125/SqueezeNet_v1.1",
    ),
};

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some(NAME),
    slug: Some(NAME),
    summary: "Load the pretrained SqueezeNet v1.1 image classifier.",
    description: "`net = squeezenet` returns a DAGNetwork trained on ImageNet: a 227-by-227-by-3 image input with zero-center normalization, 68 layers, and 1000 classes. Use `classify(net,I)` on a 227-by-227 RGB image, for example after `imresize(I,[227 227])`.",
    keywords: &["deep learning", "pretrained network", "image classification", "SqueezeNet", "ImageNet"],
    related: &["importCaffeNetwork", "classify", "predict", "imresize", "exportONNXNetwork"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Installing the model",
            paragraphs: &[
                "RunMat does not bundle model weights. Run `runmat models install squeezenet` once. It downloads the authors' SqueezeNet v1.1 Caffe deployment and weights (BSD-2-Clause) and the ImageNet class list from the ONNX model zoo (Apache-2.0) at pinned revisions, and checks each file's length and SHA-256 digest. Pass `--from DIR` to install files you downloaded yourself. Set RUNMAT_MODEL_DIR to use another model folder.",
                "Without the files, `squeezenet` raises RunMat:squeezenet:ModelNotInstalled with the install command.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "The network",
            paragraphs: &[
                "The network is the `importCaffeNetwork` import of the installed files. Layer names are the Caffe names with '/' replaced by '-', such as fire2-squeeze1x1 and fire2-concat. The image input subtracts the training mean, 123, 117 and 104 for red, green and blue. The classification output lists the ImageNet class names in score order, using the first WordNet synonym of each class (\"bell pepper\"). Where two classes share that name, the second gets its next synonym or WordNet ID in parentheses, such as \"crane (n03126707)\".",
                "'Weights','none' (an untrained layer graph) is not supported yet.",
            ],
        },
    ],
    examples: &[],
    example_exemption: Some("Needs the installed model files, which the catalog example runner does not download; the Caffe fire-module fixture test covers the same import path."),
    faqs: &[],
    links: &[SOURCE, REFERENCE, AUTHORS],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SOURCE],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Fire module: depth concatenation, Dropout and Softmax after global pooling",
            location: "crates/runmat-runtime/src/builtins/deep_learning/model/caffe/fire_tests.rs",
        }],
        notes: &[],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub const SQUEEZENET_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: NAME },
    documentation: DOCUMENTATION,
    descriptor: &SQUEEZENET_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            infer as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
        )),
        ..IMPORT_CAFFE_LAYERS_CATALOG_ENTRY.contract
    },
    ..IMPORT_CAFFE_LAYERS_CATALOG_ENTRY
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        diagnostics.push(argument_error(
            "RM-DL-SQUEEZENET-ARITY",
            "squeezenet takes no arguments or 'Weights' and a value",
            request.arguments.len().saturating_sub(1),
        ));
    }
    let result = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            // SqueezeNet's Fire modules branch and concatenate, so the
            // imported network is always a DAGNetwork.
            runtime_class: Some(runmat_types::standard::DAG_NETWORK.owned()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    );
    finish_fixed(entry, request, result, diagnostics)
}
