use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, CapabilityRequirement, EffectKind, ExecutionStackRequirement,
    ObjectFact, ShapeFact, StaticClassIdentity, StorageFact, ValueFact, ValueKindFact,
};

const PLAN: StaticClassIdentity = StaticClassIdentity::new("matlab.buildtool.Plan");

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "plan = buildplan()",
            inputs: &[],
            outputs: PLAN_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "plan = buildplan(fcns)",
            inputs: &[BuiltinParamDescriptor {
                name: "fcns",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "Cell vector of local function handles from the selected BuildFile.",
            }],
            outputs: PLAN_OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::HiddenInternal,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.BUILDPLAN.FUNCTION_HANDLES",
            identifier: Some("RunMat:buildplan:InvalidInput"),
            when: "The input is not a cell vector of local BuildFile functions.",
            message: "Expected local BuildFile function handles.",
        },
        BuiltinErrorDescriptor {
            code: "RM.BUILDPLAN.NO_BUILD_FILE",
            identifier: Some("RunMat:buildplan:BuildFileRequired"),
            when: "The host is not evaluating a selected BuildFile.",
            message: "buildplan requires an active selected BuildFile.",
        },
        BuiltinErrorDescriptor {
            code: "RM.BUILDPLAN.ROOT_FOLDER",
            identifier: Some("RunMat:buildplan:RootFolderUnavailable"),
            when: "The current folder is unavailable to standalone Plan construction.",
            message: "Cannot read the Plan root folder.",
        },
    ],
};

const PLAN_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "plan",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Typed matlab.buildtool.Plan value.",
}];

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() > 1
        || request.arguments.first().is_some_and(|input| {
            !matches!(&input.kind, ValueKindFact::Cell(_) | ValueKindFact::Unknown)
        })
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-BUILDPLAN-INPUT",
            "buildplan expects no inputs or one cell vector of local BuildFile function handles",
            0,
        ));
    }
    let plan = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(PLAN.owned()),
            handle_semantics: Some(false),
            properties_complete: false,
            properties: Default::default(),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    );
    finish_fixed(entry, request, plan, diagnostics)
}

pub const BUILDPLAN_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "buildplan" },
    category: "diagnostics",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("buildplan"), slug: Some("buildplan"),
        summary: "Create an empty build plan or collect local tasks from a selected BuildFile.",
        description: "Use `plan = buildplan()` to create an empty Plan. Add a Task with `plan(\"check\") = matlab.buildtool.Task('Description', \"Check the source\")` and set `plan.DefaultTasks = \"check\"` to choose the default task.",
        keywords: &["build plan", "BuildFile", "localfunctions"], related: &["localfunctions"],
        sections: &[
            BuiltinDocumentationSection { heading: "Edit a plan", paragraphs: &[
                "Use one nonempty string scalar to read or replace a task by name, for example `task = plan(\"check\")`. The result is a `matlab.buildtool.Task` value. Edit `Description` or `Dependencies` when defining a standalone plan. Invalid assignments leave the plan unchanged.",
                "Set `DefaultTasks` to a string vector, a character vector, or a cell vector of character vectors. The plan stores the names in a string row vector in the order you supplied them.",
                "The root of a standalone plan is the current folder. Its tasks can contain metadata. Executable actions are admitted only while evaluating their selected BuildFile.",
            ] },
            BuiltinDocumentationSection { heading: "Collect tasks from a BuildFile", paragraphs: &[
                "In the selected BuildFile, use `plan = buildplan(localfunctions)` or pass an explicit cell vector such as `buildplan({@compileTask, @testTask})`. RunMat uses local functions with the case-insensitive `Task` suffix and uses the first help line as each task's description. The plan's root is the folder of the selected BuildFile.",
                "Set `plan.DefaultTasks` before returning the Plan. Within the BuildFile, assign the complete `Actions` list using handles admitted during that invocation. Run or list tasks from a native terminal with `runmat buildtool` or `runmat buildtool -tasks`.",
            ] },
        ],
        example_exemption: Some("The standalone and selected-file constructor forms are exercised by the BuildFile interpreter fixture."),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete, inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab, async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        purity: BuiltinPurity::Impure, semantic_kind: BuiltinSemanticKind::General, workspace_effect: None, environment_effect: None,
        effects: &[EffectKind::EnvironmentRead, EffectKind::HostCallback, EffectKind::MayThrow], capabilities: &[CapabilityRequirement::HostRuntime],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned, portability: BuiltinPortability::NativeOnly,
        accelerator: BuiltinAcceleratorPolicy::Forbidden, residency: BuiltinResidencyPolicy::Host,
        fusion: BuiltinFusionPolicy::Boundary, distributed: BuiltinDistributedPolicy::Unsupported,
    },
    link: BuiltinLinkContract {
        reachability: BuiltinReachability::Dynamic, policy: BuiltinLinkPolicy::HostRuntime,
        execution_stack: ExecutionStackRequirement::Any, artifact_dependencies: &[],
    },
    bindings: &[BuiltinBindingDeclaration { variant: "default", availability: BuiltinBindingAvailability::TargetConditional, owned_worker: BuiltinOwnedWorkerPolicy::Forbidden }],
    extensions: &[], integer_capabilities: &[],
    integer_audit: Some(&BuiltinIntegerAuditDescriptor { kind: BuiltinIntegerAuditKind::NotApplicable, canonical_builtin: None, notes: "The sole input is a cell vector of local function handles." }),
    suppress_auto_output: false,
};

const INDEX_PLAN: BuiltinParamDescriptor = BuiltinParamDescriptor {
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
        code: "RM.BUILDPLAN.TASK_INDEXED_ACTION_FILL",
        identifier: Some("RunMat:buildplan:IndexedActionAssignmentUnavailable"),
        when: "A write targets only part of the Actions property.",
        message: "Assign the complete Task action list.",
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

const fn index_method(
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
pub const PLAN_SUBSASGN_CATALOG_ENTRY: BuiltinCatalogEntry = index_method(
    "matlab.buildtool.Plan.subsasgn",
    "matlab.buildtool.plan.subsasgn",
    "Assign a Plan property or validate and replace a named Task in the selected BuildFile.",
    &SUBSASGN,
);
pub const TASK_SUBSASGN_CATALOG_ENTRY: BuiltinCatalogEntry = index_method(
    "matlab.buildtool.Task.subsasgn",
    "matlab.buildtool.task.subsasgn",
    "Edit a detached Task description, dependency list, or complete action list.",
    &SUBSASGN,
);

const TASK_CONSTRUCTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor { label: "task = matlab.buildtool.Task()", inputs: &[], outputs: TASK_OUTPUT },
        BuiltinSignatureDescriptor {
        label: "task = matlab.buildtool.Task(Actions=action, Description=description, Dependencies=dependencies)",
        inputs: &[BuiltinParamDescriptor { name: "options", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Variadic, default: None, description: "Name-value pairs for Actions, Description, and Dependencies." }],
        outputs: TASK_OUTPUT,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::HiddenInternal,
    errors: &[
        BuiltinErrorDescriptor { code: "RM.BUILDPLAN.TASK_OPTIONS", identifier: Some("RunMat:buildplan:InvalidTaskOptions"), when: "A constructor option is unknown, repeated, or has invalid syntax.", message: "Specify Description, Dependencies, or Actions once each." },
        BuiltinErrorDescriptor { code: "RM.BUILDPLAN.TASK_ACTION", identifier: Some("RunMat:buildplan:InvalidTaskActions"), when: "Actions is not a live local handle, cell vector of live local handles, or a TaskAction vector.", message: "Supply local handles or a TaskAction vector." },
    ],
};

const TASK_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "task",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Detached Task value with an ordered action list.",
}];

fn infer_task(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish_fixed(
        entry,
        request,
        ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(StaticClassIdentity::new("matlab.buildtool.Task").owned()),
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

pub const TASK_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "matlab.buildtool.Task" },
    descriptor: &TASK_CONSTRUCTOR,
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("matlab.buildtool.Task"), slug: Some("matlab.buildtool.task"),
        summary: "Construct a Task with no actions or an ordered list of local actions.",
        description: "The no-input constructor creates an unnamed Task with an empty description, dependency list, and typed action row. In a selected BuildFile, set `Actions` to a local function handle or closure, a cell vector of those handles, or a TaskAction vector. Core runs the admitted actions in their listed order and stops the task on failure. The receiving Plan supplies the name and validates its graph.",
        keywords: &["Task", "buildplan", "local function"], related: &["buildplan"],
        sections: &[BuiltinDocumentationSection { heading: "Availability", paragraphs: &[
            "Edit `Description`, `Dependencies`, or the complete `Actions` property after construction. Nonempty actions require local functions or closures owned by the selected BuildFile. Indexed action assignment, standalone action admission, task I/O configuration, and incremental execution are unavailable.",
        ] }],
        example_exemption: Some("Action admission requires the selected BuildFile interpreter fixture."),
        status: Some(BuiltinDocumentationStatus::Partial), ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration { inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_task)), effects: &[EffectKind::HostCallback, EffectKind::MayThrow], ..BUILDPLAN_CATALOG_ENTRY.contract },
    integer_audit: None,
    ..BUILDPLAN_CATALOG_ENTRY
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &BUILDPLAN_CATALOG_ENTRY,
    &PLAN_SUBSREF_CATALOG_ENTRY,
    &PLAN_SUBSASGN_CATALOG_ENTRY,
    &TASK_SUBSASGN_CATALOG_ENTRY,
    &TASK_CATALOG_ENTRY,
];
