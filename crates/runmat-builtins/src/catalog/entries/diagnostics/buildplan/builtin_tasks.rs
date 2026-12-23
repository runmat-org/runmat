//! Constructors of the built-in task classes in `matlab.buildtool.tasks`.

use super::TASK_CATALOG_ENTRY;
use crate::catalog::inference::finish_positional;
use crate::*;
use runmat_types::{
    CallInference, CallRequest, EffectKind, ObjectFact, ShapeFact, StaticClassIdentity,
    StorageFact, ValueFact, ValueKindFact,
};

const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "options",
    ty: BuiltinParamType::NameValuePairs,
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
            label: "task = matlab.buildtool.tasks.CodeIssuesTask(Name=Value)",
            inputs: &[OPTIONS],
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
            label: "task = matlab.buildtool.tasks.TestTask(Name=Value)",
            inputs: &[OPTIONS],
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

const PCODE_SOURCE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "source",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Source files, folders and wildcard patterns: text or a FileCollection.",
};
const PCODE_OUTPUT_FOLDER: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "outputFolder",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Folder for the P-code files. The task creates it when it does not exist.",
};

const PCODE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "task = matlab.buildtool.tasks.PcodeTask(source,outputFolder)",
            inputs: &[PCODE_SOURCE, PCODE_OUTPUT_FOLDER],
            outputs: TASK_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "task = matlab.buildtool.tasks.PcodeTask(source,outputFolder,Name=Value)",
            inputs: &[PCODE_SOURCE, PCODE_OUTPUT_FOLDER, OPTIONS],
            outputs: TASK_OUTPUT,
        },
    ],
    ..TEST_DESCRIPTOR
};

const MEX_SOURCE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "sourceFiles",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description:
        "Source files and wildcard patterns compiled into one MEX file: text or a FileCollection.",
};
const MEX_OUTPUT_FOLDER: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "outputFolder",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Folder for the MEX file. The task creates it when it does not exist.",
};

const MEX_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "task = matlab.buildtool.tasks.MexTask(sourceFiles,outputFolder)",
            inputs: &[MEX_SOURCE, MEX_OUTPUT_FOLDER],
            outputs: TASK_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "task = matlab.buildtool.tasks.MexTask(sourceFiles,outputFolder,Name=Value)",
            inputs: &[MEX_SOURCE, MEX_OUTPUT_FOLDER, OPTIONS],
            outputs: TASK_OUTPUT,
        },
    ],
    ..TEST_DESCRIPTOR
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish_positional(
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
    "Create a task that analyzes source files for code issues and fails when the count of errors, warnings or information messages exceeds its threshold. `sourceFiles` defaults to the plan root folder. Options: SourceFiles, IncludeSubfolders (default true), ErrorThreshold (default 0), WarningThreshold (default Inf), InfoThreshold (default Inf), Configuration (\"active\" (default), \"factory\" or a Code Analyzer configuration file path), Results (result files: `.sarif` writes a SARIF report, `.mat` saves the report as the struct `issues`, with the Issues and SuppressedIssues tables as struct arrays; the property is a FileCollection, so `plan(\"check\").Results.paths` lists them), Description and Dependencies. The task always runs; it never skips as up to date. Suppressed issues are not counted.",
);

pub(super) const TEST_TASK_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.buildtool.tasks.TestTask",
    "matlab.buildtool.tasks.testtask",
    &TEST_DESCRIPTOR,
    concat!(
        "Create a task that runs tests and fails when any test fails or is incomplete. `tests` defaults to the plan root folder. ",
        "Options: SourceFiles, IncludeSubfolders (default true), Tag (run only the tests with one of these tags), ",
        "OutputDetail and LoggingLevel (an integer from 0 to 4, a Verbosity name, or a `matlab.automation.Verbosity` member; the properties hold the Verbosity member, or `[]` for the runner default), ",
        "Strict (default false; a warning a test issues is a verification failure), SupportingFiles (test data and helper files, also task Inputs), ",
        "TestResults (`.xml` JUnit, `.html`, `.pdf`, or `.mat` with the TestResult array as `results`), ",
        "CodeCoverageResults (`.xml` Cobertura, `.html`, or `.mat` with the coverage summary as `coverage`; requires SourceFiles; `addCodeCoverage(task, results)` adds more), Description and Dependencies. ",
        "Result files are task Outputs. With nonempty SourceFiles the task declares the tests, source files and supporting files as Inputs and skips as up to date when none of them changed; without SourceFiles it always runs.",
    ),
);

pub(super) const PCODE_TASK_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.buildtool.tasks.PcodeTask",
    "matlab.buildtool.tasks.pcodetask",
    &PCODE_DESCRIPTOR,
    "Create a task that writes RunMat P-code files with `pcode`. A source file produces `<outputFolder>/<name>.p`; a source folder produces one P-code file for each `.m` file at any depth below it and keeps the folder structure under the output folder; each file a wildcard pattern matches goes directly under the output folder. Options: Algorithm (\"R2022a\", the default, or \"R2007b\"), PreserveSourceFolder (default false; true also keeps the source folder's own name), Description and Dependencies. `PcodeFiles` is a FileCollection of the P-code files for the source files found when the task is constructed. The task declares the source as Inputs and PcodeFiles as Outputs, so it skips as up to date until a source, a P-code file or the BuildFile changes.",
);

pub(super) const MEX_TASK_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.buildtool.tasks.MexTask",
    "matlab.buildtool.tasks.mextask",
    &MEX_DESCRIPTOR,
    "Create a task that builds one MEX file from its source files with `mex`. The MEX file is `<outputFolder>/<Filename>.<mexext>`. Options: Filename (default: the name of the first source file), Options (a string vector of `mex` options such as \"-R2018a\", passed after the source files), Description and Dependencies. `MexFile` is a FileCollection of the MEX file. The task declares SourceFiles as Inputs and MexFile as Outputs, so it skips as up to date until a source file, the MEX file or the BuildFile changes.",
);

const COVERAGE_TASK: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "task",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "TestTask with SourceFiles.",
};

const COVERAGE_RESULTS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "results",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Coverage result files (.html, .xml or .mat): text or a FileCollection.",
};

const ADD_CODE_COVERAGE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "task = addCodeCoverage(task,results)",
            inputs: &[COVERAGE_TASK, COVERAGE_RESULTS],
            outputs: TASK_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "task = addCodeCoverage(task,results,Metrics=metrics)",
            inputs: &[COVERAGE_TASK, COVERAGE_RESULTS, OPTIONS],
            outputs: TASK_OUTPUT,
        },
    ],
    ..TEST_DESCRIPTOR
};

pub(super) const ADD_CODE_COVERAGE_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.buildtool.tasks.TestTask.addCodeCoverage",
    "matlab.buildtool.tasks.testtask.addcodecoverage",
    &ADD_CODE_COVERAGE_DESCRIPTOR,
    "Return the TestTask with more code coverage result files: `plan(\"test\") = TestTask(SourceFiles=\"src\").addCodeCoverage(\"code-coverage/results.xml\")`. `.xml` writes a Cobertura report, `.html` an HTML report, `.mat` saves the coverage summary as `coverage`. The task needs SourceFiles. `Metrics` (or the older `MetricLevel`) accepts \"statement\", which measures statement and function coverage; the other metrics need MATLAB Test and are rejected.",
);
