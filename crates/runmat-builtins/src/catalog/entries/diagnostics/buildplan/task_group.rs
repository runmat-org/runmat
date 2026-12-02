//! `matlab.buildtool.TaskGroup`: a group of tasks a Plan stores under one
//! name and runs as one task.

use super::{finish_fixed, TASK_CATALOG_ENTRY};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, EffectKind, ObjectFact, ShapeFact, StaticClassIdentity,
    StorageFact, ValueFact, ValueKindFact,
};

const TASKS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "tasks",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Row vector of matlab.buildtool.Task values (plain or built-in task classes) that become the members of the group.",
};

const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "options",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Name-value pairs for TaskNames, Description and Dependencies.",
};

const GROUP_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "group",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "TaskGroup value. Its Name is empty until a Plan stores it.",
}];

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "group = matlab.buildtool.TaskGroup(tasks)",
            inputs: &[TASKS],
            outputs: GROUP_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "group = matlab.buildtool.TaskGroup(tasks,Name=Value)",
            inputs: &[TASKS, OPTIONS],
            outputs: GROUP_OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::HiddenInternal,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.BUILDPLAN.TASK_GROUP_OPTIONS",
            identifier: Some("RunMat:buildplan:InvalidTaskGroupOptions"),
            when: "The tasks argument is missing, or an option is unknown, repeated, or has invalid syntax.",
            message: "Specify TaskNames, Description or Dependencies once each.",
        },
        BuiltinErrorDescriptor {
            code: "RM.BUILDPLAN.TASK_NAMES",
            identifier: Some("RunMat:buildplan:InvalidTaskNames"),
            when: "TaskNames does not have one name for each task.",
            message: "TaskNames must name each task of the group once.",
        },
        BuiltinErrorDescriptor {
            code: "RM.BUILDPLAN.NESTED_GROUP",
            identifier: Some("RunMat:buildplan:NestedTaskGroup"),
            when: "A member is a TaskGroup, or a task name has more than one colon.",
            message: "RunMat plans hold one level of task groups.",
        },
    ],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish_fixed(
        entry,
        request,
        ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(StaticClassIdentity::new("matlab.buildtool.TaskGroup").owned()),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(false),
            }),
            ShapeFact::Scalar,
            StorageFact::Opaque,
        ),
        Vec::new(),
    )
}

pub(super) const TASK_GROUP_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity {
        name: "matlab.buildtool.TaskGroup",
    },
    descriptor: &DESCRIPTOR,
    documentation: BuiltinDocumentation {
        title: Some("matlab.buildtool.TaskGroup"),
        slug: Some("matlab.buildtool.taskgroup"),
        summary: "Group tasks under one name so that a build runs, skips or depends on all of them together.",
        description: "`group = matlab.buildtool.TaskGroup(tasks)` groups a row vector of tasks. Options: `TaskNames` (one name per task; default \"task1\" ... \"taskN\"), `Description` and `Dependencies`. Store the group in a plan with `plan(\"mex\") = group`; each member is then named `mex:<taskName>`. Assigning `plan(\"mex:explore\") = task` adds a member to the group `mex`, and creates the group when the plan has none.",
        keywords: &["TaskGroup", "buildtool", "buildplan", "task group"],
        related: &["buildplan", "buildtool", "matlab.buildtool.Task"],
        sections: &[BuiltinDocumentationSection {
            heading: "Running and listing groups",
            paragraphs: &[
                "`buildtool mex` runs every member of the group `mex` and their dependencies; `buildtool mex:explore` runs one member. `buildtool -skip mex` skips every member. A task whose `Dependencies` names a group depends on every member. The group's own `Dependencies` apply to each member.",
                "`plan(\"mex\")` returns the group; `plan(\"mex\").Tasks` is its row of member tasks, and `plan(\"mex:explore\")` returns one member. `plan(\"mex\").Description = \"Build MEX files\"` edits the group in place.",
                "`buildtool -tasks` lists a group as one entry with its description; `buildtool -tasks all` also lists each member under its full name. `plot(plan)` draws a group as one node and `plot(plan, ShowAllTasks=true)` draws its members.",
                "RunMat plans hold one level of groups: a name with more than one colon raises `RunMat:buildplan:NestedTaskGroup`.",
            ],
        }],
        example_exemption: Some("Groups are stored in a Plan of a selected BuildFile; the CLI buildtool tests run the examples."),
        ..TASK_CATALOG_ENTRY.documentation
    },
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        effects: &[EffectKind::MayThrow],
        ..TASK_CATALOG_ENTRY.contract
    },
    ..TASK_CATALOG_ENTRY
};
