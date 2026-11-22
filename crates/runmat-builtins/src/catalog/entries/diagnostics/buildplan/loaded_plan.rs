use super::{index_method, DESCRIPTOR, INDEX_PLAN, PLAN_OUTPUT};
use crate::*;
use runmat_types::EffectKind;

const FILE_OR_FOLDER: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "fileOrFolder",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Selected BuildFile or folder text.",
};
const TASK_NAMES: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "taskName",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "String vector, character vector, or cell vector of character vectors.",
};
const RUN_RESULT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "result",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Typed matlab.buildtool.BuildResult from the completed serial run.",
}];
const RUN_OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "Name, Value",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Skip named tasks or continue independent tasks after an action failure.",
};
const LOAD_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "plan = matlab.buildtool.Plan.load",
            inputs: &[],
            outputs: PLAN_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "plan = matlab.buildtool.Plan.load(fileOrFolder)",
            inputs: &[FILE_OR_FOLDER],
            outputs: PLAN_OUTPUT,
        },
    ],
    errors: &[],
    ..DESCRIPTOR
};
const RUN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "result = run(plan)",
            inputs: &[INDEX_PLAN],
            outputs: RUN_RESULT,
        },
        BuiltinSignatureDescriptor {
            label: "result = run(plan, taskName)",
            inputs: &[INDEX_PLAN, TASK_NAMES],
            outputs: RUN_RESULT,
        },
        BuiltinSignatureDescriptor {
            label: "result = run(plan, Name=Value)",
            inputs: &[INDEX_PLAN, RUN_OPTIONS],
            outputs: RUN_RESULT,
        },
        BuiltinSignatureDescriptor {
            label: "result = run(plan, taskName, Name=Value)",
            inputs: &[INDEX_PLAN, TASK_NAMES, RUN_OPTIONS],
            outputs: RUN_RESULT,
        },
    ],
    ..LOAD_DESCRIPTOR
};

pub(super) const PLAN_LOAD_ENTRY: BuiltinCatalogEntry = plan_method(
    "matlab.buildtool.Plan.load",
    "matlab.buildtool.plan.load",
    "Load an editable Plan from the current folder or a selected BuildFile in a native foreground interpreter.",
    &LOAD_DESCRIPTOR,
    &[
        EffectKind::EnvironmentRead,
        EffectKind::FilesystemRead,
        EffectKind::HostCallback,
        EffectKind::MaySuspend,
        EffectKind::MayThrow,
    ],
);
pub(super) const PLAN_RUN_ENTRY: BuiltinCatalogEntry = plan_run_entry();
const fn plan_run_entry() -> BuiltinCatalogEntry {
    let entry = plan_method(
        "matlab.buildtool.Plan.run",
        "matlab.buildtool.plan.run",
        "Run default or named serial tasks from a Plan loaded in this session.",
        &RUN_DESCRIPTOR,
        &[
            EffectKind::EnvironmentRead,
            EffectKind::FilesystemRead,
            EffectKind::FilesystemWrite,
            EffectKind::Clock,
            EffectKind::HostCallback,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
    );
    BuiltinCatalogEntry {
        documentation: BuiltinDocumentation {
            sections: &[BuiltinDocumentationSection {
                heading: "Skip or continue tasks",
                paragraphs: &[
                    "Use `Skip` to omit a named task. Explicitly skipped tasks do not block their dependents. Use `ContinueOnFailure=true` to run independent tasks after a failed action; dependent tasks are skipped.",
                    "Pass `Skip` as a string vector or character vector. Cell vectors of character vectors work after a task selection or another option. Use a string vector when `Skip` is the first option and no task is selected.",
                    "Task arguments, build environment setup and teardown, and incremental results are unavailable in this runner.",
                ],
            }],
            ..entry.documentation
        },
        ..entry
    }
}
const fn plan_method(
    name: &'static str,
    slug: &'static str,
    summary: &'static str,
    descriptor: &'static BuiltinDescriptor,
    effects: &'static [EffectKind],
) -> BuiltinCatalogEntry {
    let entry = index_method(name, slug, summary, descriptor);
    BuiltinCatalogEntry {
        contract: BuiltinContractDeclaration {
            maturity: BuiltinContractMaturity::Incomplete,
            effects,
            ..entry.contract
        },
        documentation: BuiltinDocumentation {
            example_exemption: Some("The native foreground Plan integration fixture exercises the selected load/edit/run path."),
            ..entry.documentation
        },
        ..entry
    }
}
