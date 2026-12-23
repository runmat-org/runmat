use super::documentation::{GCP_DOCUMENTATION, PARPOOL_DOCUMENTATION};
use super::*;

mod inference;

const MESSAGE_EFFECTS: [runmat_types::EffectKind; 3] = [
    runmat_types::EffectKind::MaySuspend,
    runmat_types::EffectKind::MayThrow,
    runmat_types::EffectKind::PoolCommunication,
];

const POOL_PARAMETER: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "pool",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Execution pool owned by the current RunMat session.",
};
const POOL_OUTPUT: [BuiltinParamDescriptor; 1] = [POOL_PARAMETER];
const GCP_OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "pool",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Current session pool, or an empty double matrix for 'nocreate' without a pool.",
}];
const PARPOOL_INPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "options",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description:
        "Optional local cluster object (its PreferredPoolNumWorkers sets the default size and each worker starts with its NumThreads), pool kind, positive count or inclusive range, and pinned local AttachedFiles.",
}];
const GCP_INPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "option",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Optional,
    default: None,
    description: "Use 'nocreate' to inspect the current pool without creating one.",
}];
const PARPOOL_SIGNATURES: [BuiltinSignatureDescriptor; 2] = [
    BuiltinSignatureDescriptor {
        label: "pool = parpool(___)",
        inputs: &PARPOOL_INPUTS,
        outputs: &POOL_OUTPUT,
    },
    BuiltinSignatureDescriptor {
        label: "pool = parpool(___, 'AttachedFiles', paths)",
        inputs: &PARPOOL_INPUTS,
        outputs: &POOL_OUTPUT,
    },
];
const GCP_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "pool = gcp(option)",
    inputs: &GCP_INPUTS,
    outputs: &GCP_OUTPUT,
}];
const PARPOOL_ERRORS: [BuiltinErrorDescriptor; 1] = [BuiltinErrorDescriptor {
    code: "RM.PARALLEL.POOL_INVALID_INPUT",
    identifier: Some("RunMat:parpool:InvalidInput"),
    when: "The requested pool kind, worker count, or option is invalid for the active host.",
    message: "parpool: invalid pool request",
}];
const GCP_ERRORS: [BuiltinErrorDescriptor; 1] = [BuiltinErrorDescriptor {
    code: "RM.PARALLEL.GCP_INVALID_INPUT",
    identifier: Some("RunMat:gcp:InvalidInput"),
    when: "An argument other than 'nocreate' is supplied, or more than one argument is supplied.",
    message: "gcp accepts no arguments or the option 'nocreate'",
}];
pub const PARPOOL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &PARPOOL_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &PARPOOL_ERRORS,
};
pub const GCP_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &GCP_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &GCP_ERRORS,
};
parallel_entry!(
    PARPOOL_CATALOG_ENTRY,
    "parpool",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(inference::infer_parpool)),
    PARPOOL_DOCUMENTATION,
    PARPOOL_DESCRIPTOR,
    BuiltinContractMaturity::Incomplete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &POOL_WRITE_EFFECTS,
    BuiltinSemanticKind::ExecutorIntrinsic(crate::BuiltinExecutorIntrinsic::Parallel(
        crate::ParallelExecutorIntrinsic::EnsurePool
    ))
);
parallel_entry!(
    GCP_CATALOG_ENTRY,
    "gcp",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(inference::infer_gcp)),
    GCP_DOCUMENTATION,
    GCP_DESCRIPTOR,
    BuiltinContractMaturity::DynamicByDesign,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &POOL_WRITE_EFFECTS,
    BuiltinSemanticKind::ExecutorIntrinsic(crate::BuiltinExecutorIntrinsic::Parallel(
        crate::ParallelExecutorIntrinsic::CurrentPool
    ))
);

pub const BACKGROUND_POOL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "p = backgroundPool",
        inputs: &[],
        outputs: &POOL_OUTPUT,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[],
};
parallel_entry!(
    BACKGROUND_POOL_CATALOG_ENTRY,
    "backgroundPool",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(
        inference::infer_background_pool
    )),
    super::documentation::BACKGROUND_POOL_DOCUMENTATION,
    BACKGROUND_POOL_DESCRIPTOR,
    BuiltinContractMaturity::DynamicByDesign,
    BuiltinAsyncBehavior::NeverSuspends,
    BuiltinPurity::Impure,
    &[
        runmat_types::EffectKind::EnvironmentRead,
        runmat_types::EffectKind::EnvironmentWrite,
        runmat_types::EffectKind::MayThrow
    ]
);

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &BACKGROUND_POOL_CATALOG_ENTRY,
    &DATA_QUEUE_CATALOG_ENTRY,
    &POLLABLE_QUEUE_CATALOG_ENTRY,
    &QUEUE_SEND_CATALOG_ENTRY,
    &QUEUE_POLL_CATALOG_ENTRY,
    &QUEUE_AFTER_EACH_CATALOG_ENTRY,
    &STORE_CURRENT_CATALOG_ENTRY,
    &STORE_SUBSREF_CATALOG_ENTRY,
    &STORE_SUBSASGN_CATALOG_ENTRY,
    &STORE_GET_CATALOG_ENTRY,
    &STORE_PUT_CATALOG_ENTRY,
    &STORE_KEYS_CATALOG_ENTRY,
    &STORE_ISKEY_CATALOG_ENTRY,
    &STORE_REMOVE_CATALOG_ENTRY,
    &POOL_CONSTANT_CATALOG_ENTRY,
    &COMPOSITE_CATALOG_ENTRY,
    &GCP_CATALOG_ENTRY,
    &PARPOOL_CATALOG_ENTRY,
];

const COMPOSITE_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "c",
    description: "One initially unset entry per selected worker.",
    ..POOL_PARAMETER
}];
const WORKERS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "nworkers",
    description: "Positive worker count, Inf or inclusive range.",
    ..POOL_PARAMETER
};
pub const COMPOSITE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "c = Composite",
            inputs: &[],
            outputs: COMPOSITE_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "c = Composite(nworkers)",
            inputs: &[WORKERS],
            outputs: COMPOSITE_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "c = Composite(pool)",
            inputs: &POOL_OUTPUT,
            outputs: COMPOSITE_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "c = Composite(pool,nworkers)",
            inputs: &[POOL_PARAMETER, WORKERS],
            outputs: COMPOSITE_OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM.PARALLEL.COMPOSITE_INVALID_INPUT",
        identifier: Some("RunMat:CompositeInvalidInput"),
        when: "Worker selection or pool is invalid.",
        message: "Composite expects an optional active pool and a positive worker count or range",
    }],
};
parallel_entry!(
    COMPOSITE_CATALOG_ENTRY,
    "Composite",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(
        inference::infer_composite
    )),
    super::documentation::COMPOSITE_DOCUMENTATION,
    COMPOSITE_DESCRIPTOR,
    BuiltinContractMaturity::DynamicByDesign,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &POOL_WRITE_EFFECTS
);

pub const POOL_CONSTANT_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "c = parallel.pool.Constant(X)",
        inputs: &[BuiltinParamDescriptor {
            name: "X",
            description:
                "Data to share with workers or a zero-argument function that builds the value.",
            ..POOL_PARAMETER
        }],
        outputs: &[BuiltinParamDescriptor {
            name: "c",
            description: "Constant with a read-only Value property.",
            ..POOL_PARAMETER
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM.PARALLEL.CONSTANT_WORKER_INITIALIZATION",
        identifier: Some("RunMat:ConstantWorkerInitialization"),
        when: "The argument requires worker initialization.",
        message: "This input requires initialization on each worker",
    }],
};
parallel_entry!(
    POOL_CONSTANT_CATALOG_ENTRY,
    "parallel.pool.Constant",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(inference::infer_constant)),
    super::documentation::POOL_CONSTANT_DOCUMENTATION,
    POOL_CONSTANT_DESCRIPTOR,
    BuiltinContractMaturity::Incomplete,
    BuiltinAsyncBehavior::NeverSuspends,
    BuiltinPurity::Impure,
    &CURRENT_EFFECTS
);

pub const DATA_QUEUE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "q = parallel.pool.DataQueue()",
        inputs: &[],
        outputs: &[BuiltinParamDescriptor {
            name: "q",
            description: "Data queue.",
            ..POOL_PARAMETER
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[],
};
parallel_entry!(
    DATA_QUEUE_CATALOG_ENTRY,
    "parallel.pool.DataQueue",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(
        inference::infer_data_queue
    )),
    super::documentation::DATA_QUEUE_DOCUMENTATION,
    DATA_QUEUE_DESCRIPTOR,
    BuiltinContractMaturity::Incomplete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &POOL_WRITE_EFFECTS
);
pub const POLLABLE_QUEUE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "q = parallel.pool.PollableDataQueue()",
            inputs: &[],
            outputs: &[BuiltinParamDescriptor {
                name: "q",
                description: "Data queue.",
                ..POOL_PARAMETER
            }],
        },
        BuiltinSignatureDescriptor {
            label: "q = parallel.pool.PollableDataQueue(Destination, destination)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "Destination",
                    description: "Destination option name.",
                    ..POOL_PARAMETER
                },
                BuiltinParamDescriptor {
                    name: "destination",
                    description: "The creator or any participant.",
                    ..POOL_PARAMETER
                },
            ],
            outputs: &[BuiltinParamDescriptor {
                name: "q",
                description: "Data queue.",
                ..POOL_PARAMETER
            }],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[],
};
parallel_entry!(
    POLLABLE_QUEUE_CATALOG_ENTRY,
    "parallel.pool.PollableDataQueue",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(
        inference::infer_pollable_queue
    )),
    super::documentation::POLLABLE_QUEUE_DOCUMENTATION,
    POLLABLE_QUEUE_DESCRIPTOR,
    BuiltinContractMaturity::Incomplete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &POOL_WRITE_EFFECTS
);
pub const QUEUE_SEND_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "send(q, data)",
        inputs: &[
            BuiltinParamDescriptor {
                name: "q",
                description: "Data queue.",
                ..POOL_PARAMETER
            },
            BuiltinParamDescriptor {
                name: "data",
                description: "Message value.",
                ..POOL_PARAMETER
            },
        ],
        outputs: &[],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[],
};
parallel_entry!(
    QUEUE_SEND_CATALOG_ENTRY,
    "send",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(
        inference::infer_queue_send
    )),
    super::documentation::QUEUE_SEND_DOCUMENTATION,
    QUEUE_SEND_DESCRIPTOR,
    BuiltinContractMaturity::Incomplete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &MESSAGE_EFFECTS
);
pub const QUEUE_POLL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "[data, received] = poll(q)",
            inputs: &[BuiltinParamDescriptor {
                name: "q",
                description: "Data queue.",
                ..POOL_PARAMETER
            }],
            outputs: &[
                BuiltinParamDescriptor {
                    name: "data",
                    description: "Message value.",
                    ..POOL_PARAMETER
                },
                BuiltinParamDescriptor {
                    name: "received",
                    description: "True when a message was received.",
                    ..POOL_PARAMETER
                },
            ],
        },
        BuiltinSignatureDescriptor {
            label: "[data, received] = poll(q, timeout)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "q",
                    description: "Data queue.",
                    ..POOL_PARAMETER
                },
                BuiltinParamDescriptor {
                    name: "timeout",
                    description: "Maximum wait in seconds.",
                    ..POOL_PARAMETER
                },
            ],
            outputs: &[
                BuiltinParamDescriptor {
                    name: "data",
                    description: "Message value.",
                    ..POOL_PARAMETER
                },
                BuiltinParamDescriptor {
                    name: "received",
                    description: "True when a message was received.",
                    ..POOL_PARAMETER
                },
            ],
        },
    ],
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[],
};
parallel_entry!(
    QUEUE_POLL_CATALOG_ENTRY,
    "poll",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(
        inference::infer_queue_poll
    )),
    super::documentation::QUEUE_POLL_DOCUMENTATION,
    QUEUE_POLL_DESCRIPTOR,
    BuiltinContractMaturity::Incomplete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &MESSAGE_EFFECTS
);
pub const QUEUE_AFTER_EACH_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "listener = afterEach(q, callback)",
        inputs: &[
            BuiltinParamDescriptor {
                name: "q",
                description: "Data queue.",
                ..POOL_PARAMETER
            },
            BuiltinParamDescriptor {
                name: "callback",
                description: "Function handle accepting one message.",
                ..POOL_PARAMETER
            },
        ],
        outputs: &[BuiltinParamDescriptor {
            name: "listener",
            description: "Callback registration.",
            ..POOL_PARAMETER
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[],
};
parallel_entry!(
    QUEUE_AFTER_EACH_CATALOG_ENTRY,
    "afterEach",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(
        inference::infer_queue_after_each
    )),
    super::documentation::QUEUE_AFTER_EACH_DOCUMENTATION,
    QUEUE_AFTER_EACH_DESCRIPTOR,
    BuiltinContractMaturity::Incomplete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &POOL_WRITE_EFFECTS
);

const STORE_RECEIVER: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "store",
    description: "Value store of a local pool.",
    ..POOL_PARAMETER
};
const STORE_KEY: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "key",
    description: "Text key or indexing expression.",
    ..POOL_PARAMETER
};
const STORE_VALUE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "value",
    description: "Value shared with the pool.",
    ..POOL_PARAMETER
};
const STORE_RESULT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "result",
    description: "Result of the store operation.",
    ..POOL_PARAMETER
}];
macro_rules! store_entry {
    ($id:ident,$desc:ident,$name:literal,$examples:expr,$summary:literal,$label:literal,$inputs:expr,$outputs:expr) => {
        pub const $desc: BuiltinDescriptor = BuiltinDescriptor {
            signatures: &[BuiltinSignatureDescriptor {
                label: $label,
                inputs: $inputs,
                outputs: $outputs,
            }],
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: BuiltinCompletionPolicy::Public,
            errors: &[],
        };
        parallel_entry!(
            $id,
            $name,
            BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(
                inference::infer_store
            )),
            super::documentation::store_documentation($examples, $name, $summary),
            $desc,
            BuiltinContractMaturity::Incomplete,
            BuiltinAsyncBehavior::MaySuspend,
            BuiltinPurity::Impure,
            &MESSAGE_EFFECTS
        );
    };
}
store_entry!(
    STORE_CURRENT_CATALOG_ENTRY,
    STORE_CURRENT_DESCRIPTOR,
    "getCurrentValueStore",
    &[crate::BuiltinExample::checked(
        "Return the current worker’s value store.",
        "v = getCurrentValueStore();",
        "assert(isempty(v));",
        crate::BuiltinExampleHarness::Native
    )],
    "Return the current worker’s value store.",
    "store = getCurrentValueStore()",
    &[],
    &STORE_RESULT
);
store_entry!(
    STORE_SUBSREF_CATALOG_ENTRY,
    STORE_SUBSREF_DESCRIPTOR,
    "parallel.ValueStore.subsref",
    &[crate::BuiltinExample::checked(
        "Read a value by key.",
        "p = parpool('Threads',2); store = p.ValueStore; store('score') = 42; v = store('score');",
        "assert(v==42); delete(p);",
        crate::BuiltinExampleHarness::Native
    )],
    "Read a value by key.",
    "value = store(key)",
    &[STORE_RECEIVER, STORE_KEY],
    &STORE_RESULT
);
store_entry!(
    STORE_SUBSASGN_CATALOG_ENTRY,
    STORE_SUBSASGN_DESCRIPTOR,
    "parallel.ValueStore.subsasgn",
    &[crate::BuiltinExample::checked(
        "Write a value by key.",
        "p = parpool('Threads',2); store = p.ValueStore; store('score') = 42; store('score') = 9;",
        "assert(store('score')==9); delete(p);",
        crate::BuiltinExampleHarness::Native
    )],
    "Write a value by key.",
    "store(key) = value",
    &[STORE_RECEIVER, STORE_KEY, STORE_VALUE],
    &STORE_RESULT
);
store_entry!(
    STORE_GET_CATALOG_ENTRY,
    STORE_GET_DESCRIPTOR,
    "parallel.ValueStore.get",
    &[crate::BuiltinExample::checked("Read one stored value.","p = parpool('Threads',2); store = p.ValueStore; store('score') = 42; v = get(store,'score');","assert(v==42); delete(p);",crate::BuiltinExampleHarness::Native)],
    "Read one stored value.",
    "value = get(store,key)",
    &[STORE_RECEIVER, STORE_KEY],
    &STORE_RESULT
);
store_entry!(
    STORE_PUT_CATALOG_ENTRY,
    STORE_PUT_DESCRIPTOR,
    "parallel.ValueStore.put",
    &[crate::BuiltinExample::checked("Add or replace an entry.","p = parpool('Threads',2); store = p.ValueStore; store('score') = 42; put(store,'score',7);","assert(store('score')==7); delete(p);",crate::BuiltinExampleHarness::Native)],
    "Add or replace an entry.",
    "put(store,key,value)",
    &[STORE_RECEIVER, STORE_KEY, STORE_VALUE],
    &[]
);
store_entry!(
    STORE_KEYS_CATALOG_ENTRY,
    STORE_KEYS_DESCRIPTOR,
    "parallel.ValueStore.keys",
    &[crate::BuiltinExample::checked(
        "List the keys in the store.",
        "p = parpool('Threads',2); store = p.ValueStore; store('score') = 42; names = keys(store);",
        "assert(numel(names)==1); delete(p);",
        crate::BuiltinExampleHarness::Native
    )],
    "List the keys in the store.",
    "names = keys(store)",
    &[STORE_RECEIVER],
    &STORE_RESULT
);
store_entry!(
    STORE_ISKEY_CATALOG_ENTRY,
    STORE_ISKEY_DESCRIPTOR,
    "parallel.ValueStore.isKey",
    &[crate::BuiltinExample::checked("Test for an existing key.","p = parpool('Threads',2); store = p.ValueStore; store('score') = 42; found = isKey(store,'score');","assert(found); delete(p);",crate::BuiltinExampleHarness::Native)],
    "Test for an existing key.",
    "tf = isKey(store,key)",
    &[STORE_RECEIVER, STORE_KEY],
    &STORE_RESULT
);
store_entry!(
    STORE_REMOVE_CATALOG_ENTRY,
    STORE_REMOVE_DESCRIPTOR,
    "parallel.ValueStore.remove",
    &[crate::BuiltinExample::checked("Delete the entry for a key.","p = parpool('Threads',2); store = p.ValueStore; store('score') = 42; remove(store,'score');","assert(~isKey(store,'score')); delete(p);",crate::BuiltinExampleHarness::Native)],
    "Delete the entry for a key.",
    "remove(store,key)",
    &[STORE_RECEIVER, STORE_KEY],
    &[]
);
