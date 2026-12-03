use super::{index_method, DESCRIPTOR};
use crate::*;
use runmat_types::EffectKind;

const WORKER_ACTION_INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "descriptor",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Portable task descriptor: plan property values and task actions as BuildFile function references.",
    },
    BuiltinParamDescriptor {
        name: "action",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "1-based index of the action of the selected task.",
    },
    BuiltinParamDescriptor {
        name: "arguments",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Task arguments passed after the TaskContext.",
    },
];
const WORKER_ACTION_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "__runmat_buildtool_worker_action(descriptor, action, arguments...)",
        inputs: WORKER_ACTION_INPUTS,
        outputs: &[],
    }],
    completion_policy: BuiltinCompletionPolicy::HiddenInternal,
    errors: &[],
    ..DESCRIPTOR
};

pub(super) const WORKER_ACTION_ENTRY: BuiltinCatalogEntry = worker_action_entry();
const fn worker_action_entry() -> BuiltinCatalogEntry {
    let entry = index_method(
        "__runmat_buildtool_worker_action",
        "__runmat_buildtool_worker_action",
        "Run one action of a build task on a parallel pool worker for buildtool -parallel.",
        &WORKER_ACTION_DESCRIPTOR,
    );
    BuiltinCatalogEntry {
        documentation: BuiltinDocumentation {
            description: "Pool-worker entry of `buildtool -parallel`. The client sends the plan's property values and the task actions as function references into the selected BuildFile. The worker rebuilds the Plan and TaskContext from its own compiled BuildFile and calls the action with the context and the task arguments.",
            keywords: &["buildtool", "parallel", "TaskContext"],
            example_exemption: Some("Internal worker entry; the buildtool -parallel CLI tests exercise it."),
            ..entry.documentation
        },
        contract: BuiltinContractDeclaration {
            maturity: BuiltinContractMaturity::Incomplete,
            effects: &[
                EffectKind::HostCallback,
                EffectKind::MaySuspend,
                EffectKind::MayThrow,
            ],
            ..entry.contract
        },
        ..entry
    }
}
