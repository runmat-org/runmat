use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, EffectKind, ExecutionStackRequirement, ObjectFact,
    ShapeFact, StaticClassIdentity, StorageFact, ValueFact, ValueKindFact,
};

pub const MINIBATCHQUEUE_CLASS: StaticClassIdentity = StaticClassIdentity::new("minibatchqueue");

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

const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Minibatch queue source",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/sequences/minibatch_queue.rs"),
};
const COMMON_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("minibatchqueue"),
    slug: Some("minibatchqueue"),
    summary: "Prepare mini-batches from a datastore for a custom training loop.",
    description: "Create a queue from an `arrayDatastore`, `imageDatastore`, `augmentedImageDatastore`, a combined or transformed datastore, or a custom datastore class derived from `matlab.io.Datastore`, then use `hasdata` and `next` in a custom training loop. A queue handle owns its cursor; copies of that handle share progress.",
    keywords: &["minibatch", "datastore", "deep learning", "training"],
    related: &["arrayDatastore", "dlarray", "trainnet"],
    sections: &[
        BuiltinDocumentationSection { heading: "Read and repeat", paragraphs: &[
            "Use `MiniBatchSize` to set the number of observations per batch. The default is 128. `PartialMiniBatch='return'` returns a shorter last batch; set it to `'discard'` for fixed-size batches. `hasdata(q)` reports whether `next(q)` can return a batch. `reset(q)` restarts the current order, and `shuffle(q)` shuffles observations using the session random stream and restarts the cursor.",
            "Use `partition(q,n,i)` to create a queue for one of `n` partitions. Each partition owns its own progress.",
        ]},
        BuiltinDocumentationSection { heading: "Preprocessing and output", paragraphs: &[
            "Default collation stacks scalar or row observations down rows, column observations across columns, and higher-rank observations along a new dimension. A custom `MiniBatchFcn` receives a column cell array of observations and returns the declared number of outputs. Pass `numOutputs` when the callback returns multiple variables. Cast, device placement, and optional `dlarray` wrapping are applied after preprocessing.",
        ]},
        BuiltinDocumentationSection { heading: "Preprocessing environment", paragraphs: &[
            "`PreprocessingEnvironment='serial'` (the default) runs `MiniBatchFcn` in the client session. `'parallel'` runs `MiniBatchFcn` for each mini-batch on a worker of the current process pool (browser workers in the browser) and opens a pool with the default profile when none is open. `'background'` runs `MiniBatchFcn` on the current pool when one is open and in the client session otherwise. Reading the datastore, `OutputCast`, `OutputEnvironment`, `OutputAsDlarray` and `MiniBatchFormat` run in the client session in every environment.",
            "`DispatchInBackground=true` is the earlier spelling of `PreprocessingEnvironment='parallel'`. When both are given, `PreprocessingEnvironment` decides. A `MiniBatchFcn` that runs on a worker can't change client workspace state, such as global variables. Worker runs use the same callback batch path as `parfor` and the `UseParallel` solver option. When the session can't provide a native or browser worker pool, `next` with `'parallel'` throws `RunMat:Execution:ParallelCallbackUnavailable` and leaves the observation available; `'background'` runs in the client session instead.",
        ]},
        BuiltinDocumentationSection { heading: "Custom datastores", paragraphs: &[
            "A custom datastore class derived from `matlab.io.Datastore` implements `hasdata`, `read`, `reset` and `progress`. The queue reads it only when `hasdata` or `next` needs more observations. A `read` that returns a cell array or table supplies one observation per row and one variable per column; any other result is one observation with one variable. Observations that a read returns beyond the current mini-batch are kept for the next one. Without `numOutputs`, the queue has one output per variable of the first read.",
            "`reset(q)` calls the datastore's `reset`. `shuffle(q)`, `partition(q,n,i)`, and the `'background'` and `'parallel'` environments need random access to observations, so the datastore must also derive from `matlab.io.datastore.Subsettable` and implement `numobservations` and `subsetByReadIndices`. For a subsettable datastore, `next` reads only the observations of the mini-batch through `subsetByReadIndices`.",
            "`preview(ds)` on a custom datastore returns the first eight rows of its first `read`. It reads from a shallow copy of the datastore, so the read position of `ds` does not move.",
        ]},
    ],
    examples: &[BuiltinExample {
        id: "consume", title: "Read the first two observations",
        program: "q = minibatchqueue(arrayDatastore([1;2;3]), 'MiniBatchSize', 2, 'OutputAsDlarray', false, 'OutputEnvironment', 'cpu');\nb = next(q);",
        display_output: None, compatibility: BuiltinExampleCompatibility::RunMat,
        harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(b(:), single([1;2]))); assert(hasdata(q));" },
    }],
    example_exemption: None, faqs: &[], links: &[SOURCE], media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SOURCE],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::IntegrationTest,
            label: "Queue lifecycle, callback and output behavior",
            location: "crates/runmat-vm/tests/deep_learning_builtins.rs",
        }],
        notes: &[],
    },
    introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};

const METHOD_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    title: None,
    slug: None,
    sections: &[],
    examples: &[],
    example_exemption: Some(
        "The minibatchqueue reference documents the queue lifecycle and its methods.",
    ),
    ..COMMON_DOCUMENTATION
};
const INVALID: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DEEP_LEARNING.MINIBATCH_INVALID_INPUT",
    identifier: Some("RunMat:minibatchqueue:InvalidInput"),
    when: "An input, output count, queue handle, or option is invalid.",
    message: "invalid mini-batch queue argument",
};
const EMPTY: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DEEP_LEARNING.MINIBATCH_NO_DATA",
    identifier: Some("RunMat:minibatchqueue:NoData"),
    when: "No complete or permitted partial batch remains.",
    message: "the mini-batch queue has no data",
};
const UNSUPPORTED: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DEEP_LEARNING.MINIBATCH_UNSUPPORTED",
    identifier: Some("RunMat:minibatchqueue:Unsupported"),
    when: "The datastore or preprocessing environment does not have an implemented queue route.",
    message: "unsupported mini-batch queue configuration",
};
const CALLBACK: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DEEP_LEARNING.MINIBATCH_CALLBACK",
    identifier: Some("RunMat:minibatchqueue:MiniBatchFcn"),
    when: "The mini-batch preprocessing callback throws.",
    message: "mini-batch preprocessing failed",
};

const RECEIVER: BuiltinParamDescriptor = parameter(
    "q",
    BuiltinParamType::Any,
    BuiltinParamArity::Required,
    "Mini-batch queue handle.",
);
const QUEUE_INPUTS: &[BuiltinParamDescriptor] = &[
    parameter(
        "ds",
        BuiltinParamType::Any,
        BuiltinParamArity::Required,
        "Source datastore.",
    ),
    parameter(
        "numOutputs",
        BuiltinParamType::IntegerScalar,
        BuiltinParamArity::Optional,
        "Number of preprocessed output variables.",
    ),
    parameter(
        "Name,Value",
        BuiltinParamType::Any,
        BuiltinParamArity::Variadic,
        "Queue and output options.",
    ),
];
const PARTITION_INPUTS: &[BuiltinParamDescriptor] = &[
    RECEIVER,
    parameter(
        "n",
        BuiltinParamType::IntegerScalar,
        BuiltinParamArity::Required,
        "Number of partitions.",
    ),
    parameter(
        "i",
        BuiltinParamType::IntegerScalar,
        BuiltinParamArity::Required,
        "One-based partition index.",
    ),
];
const BATCH: BuiltinParamDescriptor = parameter(
    "batch",
    BuiltinParamType::Any,
    BuiltinParamArity::Variadic,
    "Requested prefix of mini-batch outputs.",
);
const TF: BuiltinParamDescriptor = parameter(
    "tf",
    BuiltinParamType::LogicalArray,
    BuiltinParamArity::Required,
    "Whether another batch is available.",
);

fn infer_queue(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let fact = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(MINIBATCHQUEUE_CLASS.owned()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(true),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    );
    crate::catalog::inference::finish_fixed(entry, request, fact, Vec::new())
}

fn infer_hasdata(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_fixed(
        entry,
        request,
        ValueFact::scalar(ValueKindFact::Logical),
        Vec::new(),
    )
}

fn infer_method(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let count = if entry.identity.name == "next" {
        request.outputs.requested.known_count().unwrap_or(1)
    } else {
        0
    };
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![ValueFact::unknown(DynamicReason::RuntimeValue); count],
        Vec::new(),
    )
}

const PLACEMENT: BuiltinPlacementContract = BuiltinPlacementContract {
    preparation: BuiltinOperandPreparation::RuntimeOwned,
    portability: BuiltinPortability::NativeAndWasm,
    accelerator: BuiltinAcceleratorPolicy::Optional,
    residency: BuiltinResidencyPolicy::Dynamic,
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
        category: "deep_learning",
        documentation,
        descriptor,
        contract: BuiltinContractDeclaration {
            maturity: BuiltinContractMaturity::Incomplete,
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

macro_rules! queue_entry {
    ($constant:ident, $name:literal, $syntax:literal, $inputs:expr, $outputs:expr, $mode:ident, $policy:ident, $documentation:expr, $infer:ident, $effects:expr) => {
        pub(super) const $constant: BuiltinCatalogEntry = entry(
            $name,
            &BuiltinDescriptor {
                signatures: &[BuiltinSignatureDescriptor {
                    label: $syntax,
                    inputs: $inputs,
                    outputs: $outputs,
                }],
                output_mode: BuiltinOutputMode::$mode,
                completion_policy: BuiltinCompletionPolicy::$policy,
                errors: &[INVALID, EMPTY, UNSUPPORTED, CALLBACK],
            },
            $documentation,
            $infer,
            $effects,
        );
    };
}
const CALL: &[EffectKind] = &[
    EffectKind::EnvironmentRead,
    EffectKind::EnvironmentWrite,
    EffectKind::MaySuspend,
    EffectKind::MayThrow,
];
const SHUFFLE_EFFECTS: &[EffectKind] = &[
    EffectKind::EnvironmentRead,
    EffectKind::EnvironmentWrite,
    EffectKind::Randomness,
    EffectKind::MaySuspend,
    EffectKind::MayThrow,
];
queue_entry!(
    QUEUE,
    "minibatchqueue",
    "q = minibatchqueue(ds, numOutputs, Name, Value)",
    QUEUE_INPUTS,
    &[RECEIVER],
    Fixed,
    Public,
    COMMON_DOCUMENTATION,
    infer_queue,
    CALL
);
queue_entry!(
    HASDATA,
    "hasdata",
    "tf = hasdata(q)",
    &[RECEIVER],
    &[TF],
    Fixed,
    MethodOnly,
    METHOD_DOCUMENTATION,
    infer_hasdata,
    CALL
);
queue_entry!(
    NEXT,
    "next",
    "[batch1,...,batchN] = next(q)",
    &[RECEIVER],
    &[BATCH],
    ByRequestedOutputCount,
    MethodOnly,
    METHOD_DOCUMENTATION,
    infer_method,
    CALL
);
queue_entry!(
    RESET,
    "reset",
    "reset(q)",
    &[RECEIVER],
    &[],
    Fixed,
    MethodOnly,
    METHOD_DOCUMENTATION,
    infer_method,
    CALL
);
queue_entry!(
    SHUFFLE,
    "shuffle",
    "shuffle(q)",
    &[RECEIVER],
    &[],
    Fixed,
    MethodOnly,
    METHOD_DOCUMENTATION,
    infer_method,
    SHUFFLE_EFFECTS
);
queue_entry!(
    PARTITION,
    "partition",
    "part = partition(q,n,i)",
    PARTITION_INPUTS,
    &[RECEIVER],
    Fixed,
    MethodOnly,
    METHOD_DOCUMENTATION,
    infer_queue,
    CALL
);
