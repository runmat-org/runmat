//! Plan, Task and FileCollection indexing methods: the hidden `subsref` and
//! `subsasgn` entries behind `plan("name")`, `plan.Property`, `fc.paths` and
//! Task property edits.

use super::BUILDPLAN_CATALOG_ENTRY;
use crate::*;
use runmat_types::{CallInference, CallRequest, EffectKind};

pub(super) const INDEX_PLAN: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "obj",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Selected RunMat Plan value.",
};
const INDEX_PATH: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "S",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Standard object subscript path.",
};
const INDEX_INPUTS: &[BuiltinParamDescriptor] = &[INDEX_PLAN, INDEX_PATH];
const ASSIGN_INPUTS: &[BuiltinParamDescriptor] = &[
    INDEX_PLAN,
    INDEX_PATH,
    BuiltinParamDescriptor {
        name: "rhs",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Replacement value for an editable Plan property.",
    },
];
const INDEX_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "value",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description:
        "Result of an object subscript read or updated Plan value after property assignment.",
}];
const INDEX_ERRORS: &[BuiltinErrorDescriptor] = &[
    BuiltinErrorDescriptor {
        code: "RM.BUILDPLAN.TASK_SUBSCRIPT",
        identifier: Some("RunMat:buildplan:InvalidTaskSubscript"),
        when: "Task lookup does not use one nonempty string scalar.",
        message: "Index a Plan with one task name.",
    },
    BuiltinErrorDescriptor {
        code: "RM.BUILDPLAN.TASK_NOT_FOUND",
        identifier: Some("RunMat:buildplan:UnknownTask"),
        when: "The task name does not occur in the Plan.",
        message: "No task matches the name.",
    },
    BuiltinErrorDescriptor {
        code: "RM.BUILDPLAN.TASK_NAME_DUPLICATE",
        identifier: Some("RunMat:buildplan:DuplicateTaskName"),
        when: "More than one task has the requested name.",
        message: "The task name is not unique.",
    },
    BuiltinErrorDescriptor {
        code: "RM.BUILDPLAN.TASK_ASSIGNMENT",
        identifier: Some("RunMat:buildplan:InvalidTaskAssignment"),
        when: "The named assignment does not supply a single Task value.",
        message: "Assign one selected Task value.",
    },
    BuiltinErrorDescriptor {
        code: "RM.BUILDPLAN.TASK_PROPERTY_REQUIRED",
        identifier: Some("RunMat:buildplan:TaskPropertyRequired"),
        when: "Task assignment does not select a writable property.",
        message: "Edit a selected Task through a writable property.",
    },
    BuiltinErrorDescriptor {
        code: "RM.BUILDPLAN.TASK_ACTION_SUBSCRIPT",
        identifier: Some("RunMat:buildplan:InvalidActionSubscript"),
        when: "An Actions write uses a selector other than a positive scalar position within the action row or immediately after it.",
        message: "Replace one action or append it at the next position.",
    },
];
const SUBSREF: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "value = subsref(obj, S)",
        inputs: INDEX_INPUTS,
        outputs: INDEX_OUTPUT,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::HiddenInternal,
    errors: INDEX_ERRORS,
};
const SUBSASGN: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "obj = subsasgn(obj, S, rhs)",
        inputs: ASSIGN_INPUTS,
        outputs: INDEX_OUTPUT,
    }],
    ..SUBSREF
};

fn infer_index(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut contract =
        runmat_types::CallContract::dynamic(runmat_types::DynamicReason::DynamicDispatch);
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    runmat_types::infer_call(&contract, request)
}

pub(super) const fn index_method(
    name: &'static str,
    slug: &'static str,
    summary: &'static str,
    descriptor: &'static BuiltinDescriptor,
) -> BuiltinCatalogEntry {
    let base = BUILDPLAN_CATALOG_ENTRY;
    BuiltinCatalogEntry {
        identity: BuiltinCatalogIdentity { name },
        documentation: BuiltinDocumentation {
            authority: BuiltinDocumentationAuthority::Catalog,
            title: Some(name),
            slug: Some(slug),
            summary,
            description: summary,
            keywords: &["buildplan", "object indexing"],
            related: &["buildplan"],
            example_exemption: Some("This method implements the ordinary Plan indexing syntax."),
            status: Some(BuiltinDocumentationStatus::Partial),
            ..BuiltinDocumentation::EMPTY
        },
        descriptor,
        contract: BuiltinContractDeclaration {
            maturity: BuiltinContractMaturity::DynamicByDesign,
            inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_index)),
            async_behavior: BuiltinAsyncBehavior::MaySuspend,
            effects: &[
                EffectKind::MaySuspend,
                EffectKind::MayThrow,
                EffectKind::Unknown,
            ],
            ..base.contract
        },
        integer_audit: None,
        ..base
    }
}

pub const PLAN_SUBSREF_CATALOG_ENTRY: BuiltinCatalogEntry = index_method(
    "matlab.buildtool.Plan.subsref",
    "matlab.buildtool.plan.subsref",
    "Read a task by name or a readable Plan property.",
    &SUBSREF,
);
pub const FILE_COLLECTION_SUBSREF_CATALOG_ENTRY: BuiltinCatalogEntry = index_method(
    "matlab.buildtool.io.FileCollection.subsref",
    "matlab.buildtool.io.filecollection.subsref",
    "Read the paths of a file collection with `fc.paths`.",
    &SUBSREF,
);
pub const PLAN_SUBSASGN_CATALOG_ENTRY: BuiltinCatalogEntry = index_method(
    "matlab.buildtool.Plan.subsasgn",
    "matlab.buildtool.plan.subsasgn",
    "Assign a Plan property or validate and replace a named Task in the selected BuildFile.",
    &SUBSASGN,
);
pub const TASK_SUBSASGN_CATALOG_ENTRY: BuiltinCatalogEntry = index_method(
    "matlab.buildtool.Task.subsasgn",
    "matlab.buildtool.task.subsasgn",
    "Edit a Task description or dependencies, replace its action list, or assign one action by position.",
    &SUBSASGN,
);
