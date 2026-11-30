use super::documentation::{
    GET_ATTACHED_FILES_DOCUMENTATION, GET_CURRENT_CLUSTER_DOCUMENTATION,
    GET_CURRENT_JOB_DOCUMENTATION, GET_CURRENT_TASK_DOCUMENTATION,
    GET_CURRENT_WORKER_DOCUMENTATION,
};
use super::*;

mod inference;
mod batch_startup_option_used;
mod max_num_comp_threads;
mod pctconfig;
mod scheduler_messages;
pub use max_num_comp_threads::*;
pub use pctconfig::*;

const CURRENT_OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "context",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Current parallel execution object, or an empty matrix when none is active.",
}];
const GET_CURRENT_TASK_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "task = getCurrentTask()",
    inputs: &[],
    outputs: &CURRENT_OUTPUT,
}];
const GET_CURRENT_WORKER_SIGNATURES: [BuiltinSignatureDescriptor; 1] =
    [BuiltinSignatureDescriptor {
        label: "worker = getCurrentWorker()",
        inputs: &[],
        outputs: &CURRENT_OUTPUT,
    }];
const GET_CURRENT_JOB_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "job = getCurrentJob()",
    inputs: &[],
    outputs: &CURRENT_OUTPUT,
}];

pub const GET_CURRENT_TASK_DESCRIPTOR: BuiltinDescriptor =
    current_descriptor(&GET_CURRENT_TASK_SIGNATURES);
pub const GET_CURRENT_WORKER_DESCRIPTOR: BuiltinDescriptor =
    current_descriptor(&GET_CURRENT_WORKER_SIGNATURES);
pub const GET_CURRENT_JOB_DESCRIPTOR: BuiltinDescriptor =
    current_descriptor(&GET_CURRENT_JOB_SIGNATURES);
const GET_CURRENT_CLUSTER_SIGNATURES: &[BuiltinSignatureDescriptor] =
    &[BuiltinSignatureDescriptor {
        label: "cluster = getCurrentCluster()",
        inputs: &[],
        outputs: &CURRENT_OUTPUT,
    }];
pub const GET_CURRENT_CLUSTER_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    errors: &[
        CURRENT_INPUT_ERROR,
        CURRENT_CONTEXT_ERROR,
        BuiltinErrorDescriptor {
            code: "RM.PARALLEL.CLUSTER_TOO_MANY_OUTPUTS",
            identifier: Some("RunMat:getCurrentCluster:TooManyOutputs"),
            when: "More than one output is requested.",
            message: "getCurrentCluster returns one cluster object or empty double matrix",
        },
        BuiltinErrorDescriptor {
            code: "RM.PARALLEL.CLUSTER_AUTHORITY_UNAVAILABLE",
            identifier: Some("RunMat:getCurrentCluster:ClusterAuthorityUnavailable"),
            when: "The worker assignment does not carry a supported parent cluster association.",
            message: "the worker has no authenticated parent cluster selection",
        },
    ],
    ..current_descriptor(GET_CURRENT_CLUSTER_SIGNATURES)
};

const CURRENT_INPUT_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.PARALLEL.CURRENT_TOO_MANY_INPUTS",
    identifier: Some("RunMat:parallel:TooManyInputs"),
    when: "An input argument is supplied.",
    message: "current-execution introspection does not accept input arguments",
};
const CURRENT_CONTEXT_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.PARALLEL.RUNTIME_CONTEXT_UNAVAILABLE",
    identifier: Some("RunMat:parallel:RuntimeContextUnavailable"),
    when: "No active runtime context is installed for the call.",
    message: "no active runtime context",
};
const CURRENT_ERRORS: [BuiltinErrorDescriptor; 2] = [CURRENT_INPUT_ERROR, CURRENT_CONTEXT_ERROR];

const fn current_descriptor(
    signatures: &'static [BuiltinSignatureDescriptor],
) -> BuiltinDescriptor {
    BuiltinDescriptor {
        signatures,
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &CURRENT_ERRORS,
    }
}
macro_rules! current_execution_entry {
    ($constant:ident, $name:literal, $rule:expr, $documentation:expr, $descriptor:ident) => {
        pub const $constant: BuiltinCatalogEntry = BuiltinCatalogEntry {
            audience: crate::BuiltinCatalogAudience::Public,
            provenance: crate::BuiltinCatalogProvenance::new(file!(), module_path!()),
            identity: BuiltinCatalogIdentity { name: $name },
            category: "parallel",
            documentation: $documentation,
            descriptor: &$descriptor,
            contract: BuiltinContractDeclaration {
                // The result depends on the scoped execution identity: it is
                // empty outside that scope and an object inside it.
                maturity: BuiltinContractMaturity::DynamicByDesign,
                inference_rule: $rule,
                compatibility: BuiltinCompatibility::Matlab,
                async_behavior: BuiltinAsyncBehavior::NeverSuspends,
                purity: BuiltinPurity::DeterministicReadOnly,
                semantic_kind: BuiltinSemanticKind::General,
                workspace_effect: None,
                environment_effect: None,
                effects: &CURRENT_EFFECTS,
                capabilities: &PARALLEL_RUNTIME,
            },
            placement: CURRENT_PLACEMENT,
            link: CURRENT_LINK,
            bindings: &crate::REQUIRED_DEFAULT_BINDING,
            extensions: &[],
            integer_capabilities: &[],
            integer_audit: None,
            suppress_auto_output: false,
        };
    };
}

current_execution_entry!(
    GET_CURRENT_TASK_CATALOG_ENTRY,
    "getCurrentTask",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(inference::infer)),
    GET_CURRENT_TASK_DOCUMENTATION,
    GET_CURRENT_TASK_DESCRIPTOR
);
current_execution_entry!(
    GET_CURRENT_WORKER_CATALOG_ENTRY,
    "getCurrentWorker",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(inference::infer)),
    GET_CURRENT_WORKER_DOCUMENTATION,
    GET_CURRENT_WORKER_DESCRIPTOR
);
current_execution_entry!(
    GET_CURRENT_JOB_CATALOG_ENTRY,
    "getCurrentJob",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(inference::infer)),
    GET_CURRENT_JOB_DOCUMENTATION,
    GET_CURRENT_JOB_DESCRIPTOR
);

pub const GET_CURRENT_CLUSTER_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity {
        name: "getCurrentCluster",
    },
    descriptor: &GET_CURRENT_CLUSTER_DESCRIPTOR,
    documentation: GET_CURRENT_CLUSTER_DOCUMENTATION,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        ..GET_CURRENT_TASK_CATALOG_ENTRY.contract
    },
    ..GET_CURRENT_TASK_CATALOG_ENTRY
};

const ATTACHED_INPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "filename", ty: BuiltinParamType::StringScalar, arity: BuiltinParamArity::Optional, default: None,
    description: "Scalar string or character vector suffix matching explicit top-level captured attachment names.",
}];
const ATTACHED_OUTPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "folder", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None,
    description: "Worker-local root or single matching path as a character vector; multiple paths as cellstr, no matches as empty cell, and client calls as empty character vector.",
}];
const GET_ATTACHED_FILES_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor { label: "folder = getAttachedFilesFolder()", inputs: &[], outputs: ATTACHED_OUTPUTS },
        BuiltinSignatureDescriptor { label: "folder = getAttachedFilesFolder(filename)", inputs: ATTACHED_INPUTS, outputs: ATTACHED_OUTPUTS },
    ],
    errors: &[
        CURRENT_CONTEXT_ERROR,
        BuiltinErrorDescriptor { code: "RM.PARALLEL.ATTACHMENTS_INVALID_INPUT", identifier: Some("RunMat:getAttachedFilesFolder:InvalidInput"), when: "More than one input, nonscalar/nontext input, missing text, NUL or over-bound query text is supplied.", message: "filename must be bounded scalar text" },
        BuiltinErrorDescriptor { code: "RM.PARALLEL.ATTACHMENTS_TOO_MANY_OUTPUTS", identifier: Some("RunMat:getAttachedFilesFolder:TooManyOutputs"), when: "More than one output is requested.", message: "getAttachedFilesFolder returns one path or path collection" },
        BuiltinErrorDescriptor { code: "RM.PARALLEL.ATTACHMENTS_ROOT_UNAVAILABLE", identifier: Some("RunMat:getAttachedFilesFolder:AttachmentRootUnavailable"), when: "The worker has no attachment-root receipt issued for the current invocation.", message: "captured attachment root unavailable for this worker invocation" },
        BuiltinErrorDescriptor { code: "RM.PARALLEL.ATTACHMENTS_UNREPRESENTABLE_PATH", identifier: Some("RunMat:getAttachedFilesFolder:UnrepresentablePath"), when: "A returned worker-local path cannot be represented as MATLAB text.", message: "captured worker attachment path cannot be represented as text" },
        BuiltinErrorDescriptor { code: "RM.PARALLEL.ATTACHMENTS_OUTPUT", identifier: Some("RunMat:getAttachedFilesFolder:Output"), when: "The selected worker's allocation budget cannot fund the returned character vector or cell array.", message: "getAttachedFilesFolder attachment path output" },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};
pub const GET_ATTACHED_FILES_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity {
        name: "getAttachedFilesFolder",
    },
    descriptor: &GET_ATTACHED_FILES_DESCRIPTOR,
    documentation: GET_ATTACHED_FILES_DOCUMENTATION,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(
            inference::infer_attachments,
        )),
        ..GET_CURRENT_TASK_CATALOG_ENTRY.contract
    },
    ..GET_CURRENT_TASK_CATALOG_ENTRY
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &batch_startup_option_used::ENTRY,
    &GET_ATTACHED_FILES_CATALOG_ENTRY,
    &GET_CURRENT_CLUSTER_CATALOG_ENTRY,
    &GET_CURRENT_JOB_CATALOG_ENTRY,
    &GET_CURRENT_TASK_CATALOG_ENTRY,
    &GET_CURRENT_WORKER_CATALOG_ENTRY,
    &MAX_NUM_COMP_THREADS_CATALOG_ENTRY,
    &PCTCONFIG_CATALOG_ENTRY,
    &scheduler_messages::MESSAGE_ENTRY,
    &scheduler_messages::HANDLER_ENTRY,
];
