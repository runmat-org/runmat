//! `matlab.buildtool.TaskGroup`: a group of tasks a Plan stores under one
//! name and runs as one task.

use super::TASK_CATALOG_ENTRY;
use crate::catalog::inference::finish_positional;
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
    ty: BuiltinParamType::NameValuePairs,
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
    finish_positional(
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
        related: &["buildplan", "matlab.buildtool.Task"],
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

const SOURCE_FILES: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "sourceFiles",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Source files: a string vector, character vector, cell vector of character vectors or FileCollection. A `*` or `**` pattern gives one task per matching file.",
};

const OUTPUT_FOLDER: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "outputFolder",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Folder for the MEX files, created when it does not exist.",
};

const FOR_EACH_OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "options",
    ty: BuiltinParamType::NameValuePairs,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Name-value pairs for CommonSourceFiles, Options, Dependencies and Description.",
};

const FOR_EACH_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "group = matlab.buildtool.tasks.MexTask.forEachFile(sourceFiles,outputFolder)",
            inputs: &[SOURCE_FILES, OUTPUT_FOLDER],
            outputs: GROUP_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "group = matlab.buildtool.tasks.MexTask.forEachFile(sourceFiles,outputFolder,Name=Value)",
            inputs: &[SOURCE_FILES, OUTPUT_FOLDER, FOR_EACH_OPTIONS],
            outputs: GROUP_OUTPUT,
        },
    ],
    errors: &[BuiltinErrorDescriptor {
        code: "RM.BUILDPLAN.FOR_EACH_FILE_OPTIONS",
        identifier: Some("RunMat:buildplan:InvalidBuiltinTask"),
        when: "An argument is missing, or an option is unknown, repeated, or has invalid syntax.",
        message: "Specify CommonSourceFiles, Options, Dependencies or Description once each.",
    }],
    ..DESCRIPTOR
};

pub(super) const MEX_FOR_EACH_FILE_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity {
        name: "matlab.buildtool.tasks.MexTask.forEachFile",
    },
    descriptor: &FOR_EACH_DESCRIPTOR,
    documentation: BuiltinDocumentation {
        title: Some("matlab.buildtool.tasks.MexTask.forEachFile"),
        slug: Some("matlab.buildtool.tasks.mextask.foreachfile"),
        summary: "Create a task group with one MexTask for each source file.",
        description: "`group = matlab.buildtool.tasks.MexTask.forEachFile(sourceFiles, outputFolder)` returns a TaskGroup with one MexTask per source file. Each task is named after its file without the extension, builds `<outputFolder>/<name>.<mexext>` and has the description \"Build <name> MEX file\". Options: `CommonSourceFiles` (compiled and linked into every MEX file), `Options` (passed to `mex`), `Dependencies` and `Description` of the group (default \"Build MEX files\"). `plan(\"mex\") = MexTask.forEachFile([\"explore.c\" \"yprime.c\"], \"output\")` stores the tasks `mex:explore` and `mex:yprime`.",
        keywords: &["MexTask", "forEachFile", "TaskGroup", "buildtool", "buildplan"],
        related: &["matlab.buildtool.tasks.MexTask", "matlab.buildtool.TaskGroup", "buildplan"],
        sections: &[],
        example_exemption: Some("Groups are stored in a Plan of a selected BuildFile; the CLI buildtool tests run the examples."),
        ..TASK_GROUP_ENTRY.documentation
    },
    ..TASK_GROUP_ENTRY
};
