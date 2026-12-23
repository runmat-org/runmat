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
const TASK_ARGUMENTS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "taskArgs",
    description: "Arguments passed to the selected tasks.",
    ..TASK_NAMES
};
const RUN_OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "Name, Value",
    ty: BuiltinParamType::NameValuePairs,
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
        BuiltinSignatureDescriptor {
            label: "result = run(plan, taskName, taskArgs, Name=Value)",
            inputs: &[INDEX_PLAN, TASK_NAMES, TASK_ARGUMENTS, RUN_OPTIONS],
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
const PATHS_INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "paths",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description:
        "Paths or wildcard patterns of files and folders, relative to the plan root folder.",
};
const COLLECTION: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "fc",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "matlab.buildtool.io.FileCollection.",
}];
const COLLECTION_PATHS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "p",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Row string array of the files and folders the collection matches now.",
}];
const FILES_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "fc = files(plan, paths)",
        inputs: &[INDEX_PLAN, PATHS_INPUT],
        outputs: COLLECTION,
    }],
    ..LOAD_DESCRIPTOR
};
const SHOW_ALL_TASKS_INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "ShowAllTasks",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Name-value option, logical or numeric 0 or 1. When true, plot each member of a task group as its own node; when false (the default), plot each group as one node.",
};
const PLOT_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "plot(plan)",
            inputs: &[INDEX_PLAN],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "plot(plan, ShowAllTasks=tf)",
            inputs: &[
                INDEX_PLAN,
                SHOW_ALL_TASKS_INPUT,
                BuiltinParamDescriptor {
                    name: "tf",
                    ty: BuiltinParamType::Any,
                    description:
                        "Logical or numeric scalar. Defaults to false when the option is omitted.",
                    ..SHOW_ALL_TASKS_INPUT
                },
            ],
            outputs: &[],
        },
    ],
    ..LOAD_DESCRIPTOR
};
const PATHS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "p = paths(fc)",
        inputs: COLLECTION,
        outputs: COLLECTION_PATHS,
    }],
    ..LOAD_DESCRIPTOR
};
const REPLACE_TEXT: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "fc",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "matlab.buildtool.io.FileCollection.",
    },
    BuiltinParamDescriptor {
        name: "old",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Text to replace in each path, as a string scalar or character vector.",
    },
    BuiltinParamDescriptor {
        name: "new",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Replacement text, as a string scalar or character vector.",
    },
];
const REPLACE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "fc2 = replace(fc, old, new)",
        inputs: REPLACE_TEXT,
        outputs: COLLECTION,
    }],
    ..LOAD_DESCRIPTOR
};
const FROM_PATHS_INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "paths",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Paths or wildcard patterns of files and folders, relative to the current folder when the collection is used.",
};
const FROM_PATHS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "fc = matlab.buildtool.io.FileCollection.fromPaths(paths)",
        inputs: &[FROM_PATHS_INPUT],
        outputs: COLLECTION,
    }],
    ..LOAD_DESCRIPTOR
};
pub(super) const FILE_COLLECTION_REPLACE_ENTRY: BuiltinCatalogEntry = plan_method(
    "matlab.buildtool.io.FileCollection.replace",
    "matlab.buildtool.io.filecollection.replace",
    "Return a file collection whose paths and wildcard patterns have one substring replaced.",
    &REPLACE_DESCRIPTOR,
    &[EffectKind::MaySuspend, EffectKind::MayThrow],
);
pub(super) const FILE_COLLECTION_FROM_PATHS_ENTRY: BuiltinCatalogEntry = plan_method(
    "matlab.buildtool.io.FileCollection.fromPaths",
    "matlab.buildtool.io.filecollection.frompaths",
    "Create a file collection from paths and wildcard patterns of files and folders.",
    &FROM_PATHS_DESCRIPTOR,
    &[EffectKind::MaySuspend, EffectKind::MayThrow],
);
pub(super) const PLAN_FILES_ENTRY: BuiltinCatalogEntry = plan_method(
    "matlab.buildtool.Plan.files",
    "matlab.buildtool.plan.files",
    "Create a file collection from paths and wildcard patterns relative to the plan root folder.",
    &FILES_DESCRIPTOR,
    &[EffectKind::MaySuspend, EffectKind::MayThrow],
);
pub(super) const PLAN_PLOT_ENTRY: BuiltinCatalogEntry = plan_plot_entry();
const fn plan_plot_entry() -> BuiltinCatalogEntry {
    let entry = plan_method(
        "matlab.buildtool.Plan.plot",
        "matlab.buildtool.plan.plot",
        "Plot the tasks of a plan as a dependency graph.",
        &PLOT_DESCRIPTOR,
        &[
            EffectKind::HostCallback,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
    );
    BuiltinCatalogEntry {
        documentation: BuiltinDocumentation {
            sections: &[BuiltinDocumentationSection {
                heading: "Dependency graph",
                paragraphs: &[
                    "`plot(plan)` draws one node per task, labeled with the task name, in the current axes. An edge with an arrowhead runs from each task to every task it depends on, so edges point from dependent tasks to depended-on tasks. Tasks that no other task depends on sit in the top layer, and each task sits one layer below the lowest task that depends on it.",
                    "`plot` returns no output. A plan with cyclic task dependencies raises `RunMat:buildplan:CyclicDependencies` and draws nothing.",
                    "Edges come from each task's `Dependencies` and from every task whose `Outputs` appear in its `Inputs`, so `plan(\"archive\").Inputs = plan(\"mex\").Outputs` draws an edge from `archive` to `mex`.",
                    "`plot(plan)` draws each task group as one node, with the edges of its members to tasks outside the group. `ShowAllTasks=true` draws each member of a group as its own node, named `group:task`; an edge to a group then points to every member.",
                ],
            }],
            ..entry.documentation
        },
        ..entry
    }
}
pub(super) const FILE_COLLECTION_PATHS_ENTRY: BuiltinCatalogEntry = plan_method(
    "matlab.buildtool.io.FileCollection.paths",
    "matlab.buildtool.io.filecollection.paths",
    "Return the paths of the files and folders in a file collection, expanding wildcard patterns.",
    &PATHS_DESCRIPTOR,
    &[
        EffectKind::FilesystemRead,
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
                    "Build environment setup and teardown are unavailable in this runner.",
                ],
            }, BuiltinDocumentationSection {
                heading: "Incremental builds",
                paragraphs: &[
                    "A task that declares `Inputs` or `Outputs` runs only when it is out of date. After a successful run, RunMat records a digest of the task's input and output files, its name and the BuildFile text in the `.buildtool` folder under the plan root. The next run skips the task when the digest is unchanged and every declared output exists, and the task result reports `UpToDate` as true with skip reason `UpToDate`.",
                    "Set `DisableIncremental` to true to run a task every time. A task with no `Inputs` and no `Outputs` always runs, and so does a task that receives task arguments.",
                    "Assign text to `Inputs` or `Outputs`, or a file collection from `files(plan, paths)` or `matlab.buildtool.io.FileCollection.fromPaths(paths)`. `paths` lists the files and folders a collection matches when it is called. `replace` returns a collection with one substring replaced in each path and pattern, so `plan(\"pcode\").Outputs = plan(\"pcode\").Inputs.replace(\".m\", \".p\")` declares one output for each input. A RunMat collection is one value that holds all of its paths; MATLAB returns one collection element per path.",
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
