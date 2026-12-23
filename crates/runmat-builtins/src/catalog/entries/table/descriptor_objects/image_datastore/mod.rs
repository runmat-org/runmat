//! Catalog entries for observation datastores: `imageDatastore`,
//! `augmentedImageDatastore`, `combine`, `transform` and `splitEachLabel`,
//! plus the methods they share.
//!
//! Reference pages (R2026a): imageDatastore, augmentedImageDatastore,
//! combine, transform and splitEachLabel.

mod documentation;

use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, EffectKind, ExecutionStackRequirement, ObjectFact,
    ShapeFact, StaticClassIdentity, StorageFact, ValueFact, ValueKindFact,
};

pub const IMAGE_DATASTORE_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("matlab.io.datastore.ImageDatastore");
pub const AUGMENTED_IMAGE_DATASTORE_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("augmentedImageDatastore");
pub const COMBINED_DATASTORE_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("matlab.io.datastore.CombinedDatastore");
pub const SEQUENTIAL_DATASTORE_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("matlab.io.datastore.SequentialDatastore");
pub const TRANSFORMED_DATASTORE_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("matlab.io.datastore.TransformedDatastore");

const fn parameter(
    name: &'static str,
    ty: BuiltinParamType,
    arity: BuiltinParamArity,
    description: &'static str,
) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty,
        arity,
        default: None,
        description,
    }
}

const INVALID: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DATASTORE.INVALID_INPUT",
    identifier: Some("RunMat:datastore:InvalidInput"),
    when: "A location, option, index, proportion or datastore handle is invalid.",
    message: "invalid datastore argument",
};
const NO_DATA: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DATASTORE.NO_DATA",
    identifier: Some("RunMat:datastore:NoMoreData"),
    when: "`read` is called after the datastore has no more data.",
    message: "no more data to read",
};
const READ_FAILED: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DATASTORE.READ_FAILED",
    identifier: Some("RunMat:datastore:ReadFailed"),
    when: "A file cannot be read or a read or transform function throws.",
    message: "datastore read failed",
};
const ERRORS: &[BuiltinErrorDescriptor] = &[INVALID, NO_DATA, READ_FAILED];

const DS: BuiltinParamDescriptor = parameter(
    "ds",
    BuiltinParamType::Any,
    BuiltinParamArity::Required,
    "Datastore handle.",
);
const ANY_OUT: BuiltinParamDescriptor = parameter(
    "out",
    BuiltinParamType::Any,
    BuiltinParamArity::Variadic,
    "Requested outputs.",
);
const REST: BuiltinParamDescriptor = parameter(
    "args",
    BuiltinParamType::Any,
    BuiltinParamArity::Variadic,
    "Further positional and name-value arguments.",
);
const fn required(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    parameter(
        name,
        BuiltinParamType::Any,
        BuiltinParamArity::Required,
        description,
    )
}
const ONE: &[BuiltinParamDescriptor] = &[required("out", "Result.")];
const TWO: &[BuiltinParamDescriptor] = &[
    required("data", "Data read."),
    parameter(
        "info",
        BuiltinParamType::Any,
        BuiltinParamArity::Optional,
        "Information about the data.",
    ),
];

const READS: &[EffectKind] = &[
    EffectKind::EnvironmentRead,
    EffectKind::EnvironmentWrite,
    EffectKind::FilesystemRead,
    EffectKind::MaySuspend,
    EffectKind::MayThrow,
];
const RANDOM_READS: &[EffectKind] = &[
    EffectKind::EnvironmentRead,
    EffectKind::EnvironmentWrite,
    EffectKind::FilesystemRead,
    EffectKind::Randomness,
    EffectKind::MaySuspend,
    EffectKind::MayThrow,
];

const PLACEMENT: BuiltinPlacementContract = BuiltinPlacementContract {
    preparation: BuiltinOperandPreparation::RuntimeOwned,
    portability: BuiltinPortability::NativeAndWasm,
    accelerator: BuiltinAcceleratorPolicy::Forbidden,
    residency: BuiltinResidencyPolicy::GatherToHost,
    fusion: BuiltinFusionPolicy::Boundary,
    distributed: BuiltinDistributedPolicy::Unsupported,
};

const fn entry(
    name: &'static str,
    descriptor: &'static BuiltinDescriptor,
    documentation: BuiltinDocumentation,
    infer: fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
    effects: &'static [EffectKind],
) -> BuiltinCatalogEntry {
    BuiltinCatalogEntry {
        audience: BuiltinCatalogAudience::Public,
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        identity: BuiltinCatalogIdentity { name },
        category: "io/datastore",
        documentation,
        descriptor,
        contract: BuiltinContractDeclaration {
            maturity: BuiltinContractMaturity::Complete,
            inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
            compatibility: BuiltinCompatibility::Matlab,
            async_behavior: BuiltinAsyncBehavior::MaySuspend,
            purity: BuiltinPurity::Impure,
            semantic_kind: BuiltinSemanticKind::General,
            workspace_effect: None,
            environment_effect: None,
            effects,
            capabilities: &[],
        },
        placement: PLACEMENT,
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
}

macro_rules! datastore_entry {
    ($constant:ident, $name:literal, $syntax:literal, $inputs:expr, $outputs:expr, $mode:ident, $policy:ident, $documentation:expr, $infer:ident, $effects:expr) => {
        pub const $constant: BuiltinCatalogEntry = entry(
            $name,
            &BuiltinDescriptor {
                signatures: &[BuiltinSignatureDescriptor {
                    label: $syntax,
                    inputs: $inputs,
                    outputs: $outputs,
                }],
                output_mode: BuiltinOutputMode::$mode,
                completion_policy: BuiltinCompletionPolicy::$policy,
                errors: ERRORS,
            },
            $documentation,
            $infer,
            $effects,
        );
    };
}

fn handle_fact(class: StaticClassIdentity) -> ValueFact {
    ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(class.owned()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(true),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    )
}

fn infer_image(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_positional(entry, request, handle_fact(IMAGE_DATASTORE_CLASS))
}

fn infer_augmented(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_positional(
        entry,
        request,
        handle_fact(AUGMENTED_IMAGE_DATASTORE_CLASS),
    )
}

fn infer_dynamic(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    if entry.descriptor.output_limit(None).is_some()
        || !entry
            .descriptor
            .accepts_input_count(request.arguments.len())
    {
        return crate::catalog::inference::finish_positional(
            entry,
            request,
            ValueFact::unknown(DynamicReason::RuntimeValue),
        );
    }
    let count = request.outputs.requested.known_count().unwrap_or(1);
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![ValueFact::unknown(DynamicReason::RuntimeValue); count],
        Vec::new(),
    )
}

datastore_entry!(
    IMAGE_DATASTORE_ENTRY,
    "imageDatastore",
    "imds = imageDatastore(location, Name, Value)",
    &[required("location", "Image location."), REST],
    ONE,
    Fixed,
    Public,
    documentation::IMAGE_DATASTORE,
    infer_image,
    READS
);
datastore_entry!(
    AUGMENTED_IMAGE_DATASTORE_ENTRY,
    "augmentedImageDatastore",
    "auimds = augmentedImageDatastore(outputSize, imds_or_X, Y, Name, Value)",
    &[
        required("outputSize", "Target size."),
        required("imds_or_X", "Source datastore or images."),
        REST
    ],
    ONE,
    Fixed,
    Public,
    documentation::AUGMENTED_IMAGE_DATASTORE,
    infer_augmented,
    READS
);
datastore_entry!(
    COMBINE_ENTRY,
    "combine",
    "dsnew = combine(ds1, ..., dsN, ReadOrder=order)",
    &[DS, REST],
    ONE,
    Fixed,
    Public,
    documentation::COMBINE,
    infer_dynamic,
    READS
);
datastore_entry!(
    TRANSFORM_ENTRY,
    "transform",
    "dsnew = transform(ds, @fcn, IncludeInfo=tf)",
    &[DS, required("fcn", "Transform function."), REST],
    ONE,
    Fixed,
    Public,
    documentation::TRANSFORM,
    infer_dynamic,
    READS
);
datastore_entry!(
    SPLIT_EACH_LABEL_ENTRY,
    "splitEachLabel",
    "[imds1, ..., imdsM] = splitEachLabel(imds, p1, ..., pN, 'randomized', Name, Value)",
    &[DS, required("p1", "First split size."), REST],
    &[ANY_OUT],
    ByRequestedOutputCount,
    Public,
    documentation::SPLIT_EACH_LABEL,
    infer_dynamic,
    RANDOM_READS
);
datastore_entry!(
    READ_DATASTORE_IMAGE_ENTRY,
    "readDatastoreImage",
    "img = readDatastoreImage(filename)",
    &[required("filename", "Image file.")],
    ONE,
    Fixed,
    Public,
    documentation::READ_DATASTORE_IMAGE,
    infer_dynamic,
    READS
);

macro_rules! method_entry {
    ($constant:ident, $name:literal, $syntax:literal, $inputs:expr, $outputs:expr, $mode:ident, $effects:expr) => {
        datastore_entry!(
            $constant,
            $name,
            $syntax,
            $inputs,
            $outputs,
            $mode,
            MethodOnly,
            documentation::METHOD,
            infer_dynamic,
            $effects
        );
    };
}

method_entry!(
    READ_ENTRY,
    "datastore.read",
    "[data, info] = read(ds)",
    &[DS],
    TWO,
    ByRequestedOutputCount,
    READS
);
method_entry!(
    READALL_ENTRY,
    "datastore.readall",
    "data = readall(ds)",
    &[DS, REST],
    ONE,
    Fixed,
    READS
);
method_entry!(
    HASDATA_ENTRY,
    "datastore.hasdata",
    "tf = hasdata(ds)",
    &[DS],
    ONE,
    Fixed,
    READS
);
method_entry!(
    RESET_ENTRY,
    "datastore.reset",
    "reset(ds)",
    &[DS],
    &[],
    Fixed,
    READS
);
method_entry!(
    PREVIEW_ENTRY,
    "datastore.preview",
    "data = preview(ds)",
    &[DS],
    ONE,
    Fixed,
    READS
);
method_entry!(
    READIMAGE_ENTRY,
    "datastore.readimage",
    "[img, info] = readimage(imds, i)",
    &[DS, required("i", "Image index.")],
    TWO,
    ByRequestedOutputCount,
    READS
);
method_entry!(
    SHUFFLE_ENTRY,
    "datastore.shuffle",
    "dsnew = shuffle(ds)",
    &[DS],
    ONE,
    Fixed,
    RANDOM_READS
);
method_entry!(
    PARTITION_ENTRY,
    "datastore.partition",
    "subds = partition(ds, n, index)",
    &[
        DS,
        required("n", "Partition count."),
        required("index", "Partition index.")
    ],
    ONE,
    Fixed,
    READS
);
method_entry!(
    NUMPARTITIONS_ENTRY,
    "datastore.numpartitions",
    "n = numpartitions(ds)",
    &[DS, REST],
    ONE,
    Fixed,
    READS
);
method_entry!(
    SUBSET_ENTRY,
    "datastore.subset",
    "subds = subset(ds, indices)",
    &[DS, required("indices", "Selected observations.")],
    ONE,
    Fixed,
    READS
);
method_entry!(
    COUNT_EACH_LABEL_ENTRY,
    "datastore.countEachLabel",
    "tbl = countEachLabel(imds)",
    &[DS],
    ONE,
    Fixed,
    READS
);

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &IMAGE_DATASTORE_ENTRY,
    &AUGMENTED_IMAGE_DATASTORE_ENTRY,
    &COMBINE_ENTRY,
    &TRANSFORM_ENTRY,
    &SPLIT_EACH_LABEL_ENTRY,
    &READ_DATASTORE_IMAGE_ENTRY,
    &READ_ENTRY,
    &READALL_ENTRY,
    &HASDATA_ENTRY,
    &RESET_ENTRY,
    &PREVIEW_ENTRY,
    &READIMAGE_ENTRY,
    &SHUFFLE_ENTRY,
    &PARTITION_ENTRY,
    &NUMPARTITIONS_ENTRY,
    &SUBSET_ENTRY,
    &COUNT_EACH_LABEL_ENTRY,
];
