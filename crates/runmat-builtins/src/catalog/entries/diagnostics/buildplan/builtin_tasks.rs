//! Constructors of the built-in task classes in `matlab.buildtool.tasks`.

use super::{finish_fixed, TASK_CATALOG_ENTRY};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, EffectKind, ObjectFact, ShapeFact, StaticClassIdentity,
    StorageFact, ValueFact, ValueKindFact,
};

const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "options",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Name-value pairs.",
};

const TASK_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "task",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Task value of the built-in class, ready to add to a plan.",
}];

const ERRORS: &[BuiltinErrorDescriptor] = &[BuiltinErrorDescriptor {
    code: "RM.BUILDPLAN.TASK_OPTIONS",
    identifier: Some("RunMat:BuildTool:TaskContext"),
    when: "An option is unknown for the class, repeated, or has an invalid value.",
    message: "Specify each documented option once with a valid value.",
}];

const CLEAN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "task = matlab.buildtool.tasks.CleanTask",
            inputs: &[],
            outputs: TASK_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "task = matlab.buildtool.tasks.CleanTask(Name=Value)",
            inputs: &[OPTIONS],
            outputs: TASK_OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::HiddenInternal,
    errors: ERRORS,
};

const SOURCE_FILES: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "sourceFiles",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Files and folders to analyze: text, wildcard patterns or a FileCollection.",
};

const CODE_ISSUES_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "task = matlab.buildtool.tasks.CodeIssuesTask",
            inputs: &[],
            outputs: TASK_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "task = matlab.buildtool.tasks.CodeIssuesTask(sourceFiles)",
            inputs: &[SOURCE_FILES],
            outputs: TASK_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "task = matlab.buildtool.tasks.CodeIssuesTask(sourceFiles,Name=Value)",
            inputs: &[SOURCE_FILES, OPTIONS],
            outputs: TASK_OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::HiddenInternal,
    errors: ERRORS,
};

const TESTS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "tests",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Test files and folders: text, wildcard patterns or a FileCollection.",
};

const TEST_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "task = matlab.buildtool.tasks.TestTask",
            inputs: &[],
            outputs: TASK_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "task = matlab.buildtool.tasks.TestTask(tests)",
            inputs: &[TESTS],
            outputs: TASK_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "task = matlab.buildtool.tasks.TestTask(tests,Name=Value)",
            inputs: &[TESTS, OPTIONS],
            outputs: TASK_OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::HiddenInternal,
    errors: ERRORS,
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish_fixed(
        entry,
        request,
        ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(StaticClassIdentity::new(entry.identity.name).owned()),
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

const fn entry(
    name: &'static str,
    slug: &'static str,
    descriptor: &'static BuiltinDescriptor,
    summary: &'static str,
) -> BuiltinCatalogEntry {
    BuiltinCatalogEntry {
        identity: BuiltinCatalogIdentity { name },
        descriptor,
        documentation: BuiltinDocumentation {
            title: Some(name),
            slug: Some(slug),
            summary,
            description: summary,
            keywords: &["buildtool", "Task", "buildplan"],
            related: &["buildplan", "matlab.buildtool.Task"],
            sections: &[],
            ..TASK_CATALOG_ENTRY.documentation
        },
        contract: BuiltinContractDeclaration {
            inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
            effects: &[EffectKind::MayThrow],
            ..TASK_CATALOG_ENTRY.contract
        },
        ..TASK_CATALOG_ENTRY
    }
}

pub(super) const CLEAN_TASK_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.buildtool.tasks.CleanTask",
    "matlab.buildtool.tasks.cleantask",
    &CLEAN_DESCRIPTOR,
    "Create a task that deletes the outputs and traces of the other tasks in the plan. Add it with `plan(\"clean\") = matlab.buildtool.tasks.CleanTask`; `buildtool clean` then deletes every file and folder that another task lists in `Outputs`, and the stored up-to-date traces, so the next build runs every task. Options: Description and Dependencies.",
);

pub(super) const CODE_ISSUES_TASK_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.buildtool.tasks.CodeIssuesTask",
    "matlab.buildtool.tasks.codeissuestask",
    &CODE_ISSUES_DESCRIPTOR,
    "Create a task that analyzes source files for code issues and fails when the count of errors, warnings or information messages exceeds its threshold. `sourceFiles` defaults to the plan root folder. Options: SourceFiles, IncludeSubfolders (default true), ErrorThreshold (default 0), WarningThreshold (default Inf), InfoThreshold (default Inf), Description and Dependencies. The task always runs; it never skips as up to date. Suppressed issues are not counted.",
);

pub(super) const TEST_TASK_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.buildtool.tasks.TestTask",
    "matlab.buildtool.tasks.testtask",
    &TEST_DESCRIPTOR,
    "Create a task that runs tests and fails when any test fails or is incomplete. `tests` defaults to the plan root folder. Options: SourceFiles, IncludeSubfolders (default true), Description and Dependencies. With nonempty SourceFiles the task declares the tests and source files as Inputs and skips as up to date when none of them changed; without SourceFiles it always runs.",
);
