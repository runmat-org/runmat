//! Local and authenticated remote batch lifecycle. Required MATLAB forms remain incomplete.
use super::*;
use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, EffectKind, ExecutionFact, ValueFact, ValueKindFact,
    ValueSequenceFact,
};

mod documentation;

fn infer_job(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_fixed(
        entry,
        request,
        ValueFact::scalar(ValueKindFact::Execution(ExecutionFact::Job {
            output: ValueSequenceFact::dynamic(),
        })),
        vec![],
    )
}
fn infer_parcluster(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_fixed(
        entry,
        request,
        ValueFact::unknown(DynamicReason::RuntimeValue),
        if entry
            .descriptor
            .accepts_input_count(request.arguments.len())
        {
            vec![]
        } else {
            vec![crate::catalog::inference::argument_error(
                "RM.PARCLUSTER.ARITY",
                "parcluster accepts at most one profile name",
                1,
            )]
        },
    )
}
fn infer_wait(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = if !(1..=3).contains(&request.arguments.len()) {
        vec![crate::catalog::inference::argument_error(
            "RM.WAIT.ARITY",
            "wait accepts job, optional state and optional timeout",
            0,
        )]
    } else {
        vec![]
    };
    let outputs = if request.arguments.len() == 3 {
        vec![ValueFact::scalar(ValueKindFact::Logical)]
    } else {
        vec![]
    };
    crate::catalog::inference::finish_fixed_outputs(entry, request, outputs, diagnostics)
}

const INPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "arguments",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Arguments for the documented local-job calling form.",
}];
const OUTPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "value",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Cluster selector or durable job handle.",
}];
const ERRORS: &[BuiltinErrorDescriptor] = &[
    BuiltinErrorDescriptor {
        code: "RM.CLUSTER.UNAVAILABLE",
        identifier: Some("RunMat:parallel:DurableJobsUnavailable"),
        when: "The current host has no durable local-job service.",
        message: "local durable-job supervisor unavailable",
    },
    BuiltinErrorDescriptor {
        code: "RM.BATCH.UNSUPPORTED_SIGNATURE",
        identifier: Some("RunMat:batch:UnsupportedSignature"),
        when: "An expression, unsupported or repeated option, explicit cluster combined with Profile, or an attachment outside the local retained function route is requested.",
        message: "batch accepts one Profile and one AttachedFiles option within supported local execution paths",
    },
    BuiltinErrorDescriptor {
        code: "RM.BATCH.PROFILE",
        identifier: Some("RunMat:batch:InvalidProfile"),
        when: "Profile is empty, missing, non-scalar, non-text, contains NUL or malformed UTF-16.",
        message: "batch Profile must be nonempty scalar text",
    },
    BuiltinErrorDescriptor {
        code: "RM.BATCH.ATTACHED_FILES",
        identifier: Some("RunMat:batch:InvalidAttachedFiles"),
        when: "AttachedFiles is not scalar text or a text vector of up to 64 nonmissing project paths.",
        message: "batch AttachedFiles accepts scalar text or a vector of up to 64 nonmissing project paths",
    },
];
const BATCH_SIGNATURES: &[BuiltinSignatureDescriptor] = &[
    BuiltinSignatureDescriptor {
        label: "job = batch(function, N, {arguments...})",
        inputs: INPUTS,
        outputs: OUTPUTS,
    },
    BuiltinSignatureDescriptor {
        label: "job = batch(cluster, function, N, {arguments...})",
        inputs: INPUTS,
        outputs: OUTPUTS,
    },
    BuiltinSignatureDescriptor {
        label: "job = batch(function, N, {arguments...}, 'Profile', profile)",
        inputs: INPUTS,
        outputs: OUTPUTS,
    },
    BuiltinSignatureDescriptor {
        label: "job = batch(function, N, {arguments...}, 'AttachedFiles', paths)",
        inputs: INPUTS,
        outputs: OUTPUTS,
    },
    BuiltinSignatureDescriptor {
        label: "job = batch(script, 'AttachedFiles', paths)",
        inputs: INPUTS,
        outputs: OUTPUTS,
    },
    BuiltinSignatureDescriptor {
        label: "job = batch(cluster, script, 'AttachedFiles', paths)",
        inputs: INPUTS,
        outputs: OUTPUTS,
    },
];
const CLUSTER_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "cluster = parcluster(profile)",
    inputs: &[BuiltinParamDescriptor {
        name: "profile",
        ty: BuiltinParamType::StringScalar,
        arity: BuiltinParamArity::Optional,
        default: Some("parallel.defaultProfile"),
        description: "Processes or local, a profile saved with saveAsProfile, or an explicit remote cluster name in the authenticated project; omission selects the default profile.",
    }],
    outputs: OUTPUTS,
}];
const WAIT_JOB: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "job",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Scalar batch job, or a parallel.Future scalar or array, to wait for.",
};
const WAIT_STATE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "state", ty: BuiltinParamType::StringScalar, arity: BuiltinParamArity::Required, default: None,
    description: "queued, running or finished. Historical queued/running states require the issuing scheduler's exact retained journal.",
};
const WAIT_TIMEOUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "timeout", ty: BuiltinParamType::NumericScalar, arity: BuiltinParamArity::Required, default: None,
    description: "Nonnegative finite scalar integer seconds within the host clock range. Zero checks without waiting.",
};
const WAIT_RESULT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "tf", ty: BuiltinParamType::LogicalArray, arity: BuiltinParamArity::Optional, default: None,
    description: "Logical scalar: true when finished is observed, false when the client wait expires. A scheduler failure raises an error.",
}];
const WAIT_SIGNATURES: &[BuiltinSignatureDescriptor] = &[
    BuiltinSignatureDescriptor {
        label: "wait(job)",
        inputs: &[WAIT_JOB],
        outputs: &[],
    },
    BuiltinSignatureDescriptor {
        label: "wait(job,state)",
        inputs: &[WAIT_JOB, WAIT_STATE],
        outputs: &[],
    },
    BuiltinSignatureDescriptor {
        label: "tf = wait(job,state,timeout)",
        inputs: &[WAIT_JOB, WAIT_STATE, WAIT_TIMEOUT],
        outputs: WAIT_RESULT,
    },
];
macro_rules! job_descriptor {
    ($name:ident, $signatures:ident) => {
        const $name: BuiltinDescriptor = BuiltinDescriptor {
            signatures: $signatures,
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: BuiltinCompletionPolicy::Public,
            errors: ERRORS,
        };
    };
}
job_descriptor!(BATCH_DESCRIPTOR, BATCH_SIGNATURES);
job_descriptor!(CLUSTER_DESCRIPTOR, CLUSTER_SIGNATURES);
const WAIT_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: WAIT_SIGNATURES,
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor { code: "RM.WAIT.INPUT", identifier: Some("RunMat:wait:InvalidJob"), when: "The job is not a scalar durable job handle.", message: "wait accepts one scalar batch job" },
        BuiltinErrorDescriptor { code: "RM.WAIT.STATE", identifier: Some("RunMat:wait:InvalidState"), when: "State is not scalar text naming queued, running or finished.", message: "invalid job wait state" },
        BuiltinErrorDescriptor { code: "RM.WAIT.HISTORY", identifier: Some("RunMat:wait:UnsupportedState"), when: "A queued/running wait requires state history not carried by current snapshots.", message: "exact historical job state is unavailable" },
        BuiltinErrorDescriptor { code: "RM.WAIT.NOT_REACHED", identifier: Some("RunMat:wait:StateNotReached"), when: "An untimed or positive-timeout historical wait observes a terminal journal with no transition to the requested state.", message: "job became terminal without the requested state" },
        BuiltinErrorDescriptor { code: "RM.WAIT.TIMEOUT", identifier: Some("RunMat:wait:InvalidTimeout"), when: "Timeout is not nonnegative finite scalar integer seconds or exceeds the host clock range.", message: "invalid job wait timeout" },
        BuiltinErrorDescriptor { code: "RM.WAIT.FAILED", identifier: Some("RunMat:wait:JobFailed"), when: "An explicit finished-state wait observes a scheduler failure rather than completed tasks.", message: "scheduler reported a failed job" },
        BuiltinErrorDescriptor { code: "RM.WAIT.OUTPUT", identifier: Some("RunMat:wait:TooManyOutputs"), when: "Output is requested without a timeout, or more than one output is requested.", message: "only the timed wait form returns one logical output" },
        BuiltinErrorDescriptor { code: "RM.WAIT.OPTIONS", identifier: Some("RunMat:wait:UnsupportedOptions"), when: "More than a state and timeout are supplied.", message: "wait accepts a job, optional state and optional timeout" },
    ],
};

parallel_entry!(
    BATCH_CATALOG_ENTRY,
    "batch",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_job)),
    documentation::for_entry(
        "batch",
        "Submit a script, expression or function as a durable local or remote job."
    ),
    BATCH_DESCRIPTOR,
    BuiltinContractMaturity::Incomplete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &SCHEDULE_EFFECTS,
    BuiltinSemanticKind::ExecutorIntrinsic(crate::BuiltinExecutorIntrinsic::Parallel(
        crate::ParallelExecutorIntrinsic::SubmitBatch
    ))
);
parallel_entry!(
    PARCLUSTER_CATALOG_ENTRY,
    "parcluster",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_parcluster)),
    documentation::for_entry(
        "parcluster",
        "Select the current session's local supervisor or an authenticated remote cluster."
    ),
    CLUSTER_DESCRIPTOR,
    BuiltinContractMaturity::Incomplete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &[
        EffectKind::EnvironmentRead,
        EffectKind::Network,
        EffectKind::MaySuspend,
        EffectKind::MayThrow,
    ]
);
parallel_entry!(
    WAIT_BASE_ENTRY,
    "wait",
    BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer_wait)),
    documentation::for_entry(
        "wait",
        "Wait for a batch job or parallel futures to reach a state."
    ),
    WAIT_DESCRIPTOR,
    BuiltinContractMaturity::Incomplete,
    BuiltinAsyncBehavior::MaySuspend,
    BuiltinPurity::Impure,
    &[
        EffectKind::Clock,
        EffectKind::MaySuspend,
        EffectKind::MayThrow
    ],
    BuiltinSemanticKind::ExecutorIntrinsic(crate::BuiltinExecutorIntrinsic::Parallel(
        crate::ParallelExecutorIntrinsic::Wait
    ))
);
// `wait(job)` and `wait(F)` have no output, so a statement never sets ans.
pub const WAIT_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    suppress_auto_output: true,
    ..WAIT_BASE_ENTRY
};

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_types::{LiteralContext, OutputSelection, RequestedOutputCount};
    fn request(inputs: usize, outputs: usize) -> CallRequest {
        CallRequest {
            arguments: vec![ValueFact::unknown(DynamicReason::RuntimeValue); inputs],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(outputs)),
        }
    }
    #[test]
    fn job_wait_output_depends_on_timeout_form_and_declares_clock_effect() {
        for inputs in [1, 2] {
            assert!(infer_wait(&request(inputs, 0), &WAIT_CATALOG_ENTRY)
                .diagnostics
                .is_empty());
            assert!(!infer_wait(&request(inputs, 1), &WAIT_CATALOG_ENTRY)
                .diagnostics
                .is_empty());
        }
        let timed = infer_wait(&request(3, 1), &WAIT_CATALOG_ENTRY);
        assert!(timed.diagnostics.is_empty());
        assert_eq!(timed.outputs[0].kind, ValueKindFact::Logical);
        assert!(timed.effects.0.contains(&EffectKind::Clock));
        assert!(!infer_wait(&request(3, 2), &WAIT_CATALOG_ENTRY)
            .diagnostics
            .is_empty());
        assert!(!infer_wait(&request(4, 0), &WAIT_CATALOG_ENTRY)
            .diagnostics
            .is_empty());
        assert_eq!(
            WAIT_CATALOG_ENTRY.contract.maturity,
            BuiltinContractMaturity::Incomplete
        );
    }
}
