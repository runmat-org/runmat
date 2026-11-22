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
pub(super) const PLAN_RUN_ENTRY: BuiltinCatalogEntry = plan_method(
    "matlab.buildtool.Plan.run",
    "matlab.buildtool.plan.run",
    "Run default or named serial tasks from a Plan loaded in this session. Task arguments and name-value options are unavailable.",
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
