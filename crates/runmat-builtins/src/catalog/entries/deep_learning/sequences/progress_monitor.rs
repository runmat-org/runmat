use super::minibatch_queue::QUEUE;
use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, ObjectFact, ShapeFact, StaticClassIdentity,
    StorageFact, ValueFact, ValueKindFact,
};

pub const TRAINING_PROGRESS_MONITOR_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("deep.TrainingProgressMonitor");

const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Training progress monitor source",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/sequences/progress_monitor.rs"),
};
const SAMPLE_SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Digit sample data source",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/sequences/sample_data.rs"),
};
const EVIDENCE: &[BuiltinEvidenceReference] = &[BuiltinEvidenceReference {
    kind: BuiltinEvidenceKind::IntegrationTest,
    label: "trainingProgressMonitor and the minibatchqueue custom training loop example",
    location: "crates/runmat-vm/tests/deep_learning_builtins.rs",
}];

const MONITOR_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("trainingProgressMonitor"),
    slug: Some("trainingProgressMonitor"),
    summary: "Track metrics and information values of a custom training loop and plot them.",
    description: "`monitor = trainingProgressMonitor` and `trainingProgressMonitor(Name=Value)` create a handle object. Set `Metrics` and `Info` to the names to track; each name starts with a letter and contains only letters, digits and underscores. `recordMetrics(monitor,step,Name=Value)` appends a `[step value]` row \
        to `MetricData` and redraws the \"Training Progress\" figure, with one subplot per metric or per group made with `groupSubPlot(monitor,groupName,metricNames)`. `updateInfo(monitor,Name=Value)` appends to the `InfoData` columns. `yscale(monitor,name,\"log\")` sets a subplot's y-axis scale, and `exportPlotAsImage(monitor,filename)` \
        saves the figure. Dot assignment (`monitor.Progress = 50`) validates the value as the constructor does; `Stop`, `MetricData` and `InfoData` are read-only. The window opens with the monitor, and its heading shows `Status`, `Progress` and the latest value of each `Info` field. Clicking its Stop button \
        sets `Stop` to true; the training loop reads `monitor.Stop` to end early.",
    keywords: &["trainingProgressMonitor", "custom training loop", "training progress", "metrics", "deep learning"],
    related: &["minibatchqueue", "dlfeval", "adamupdate"],
    sections: &[
        BuiltinDocumentationSection { heading: "Properties", paragraphs: &[
            "`Metrics`, `Info`, `XLabel` and `Status` default to `\"\"`, `Progress` to 0 (a value from 0 to 100), and `Visible` to `\"on\"`; all of them can be set with dot assignment or in the constructor. `MetricData`, `InfoData` and `Stop` are read-only. `Stop` stays false: the figure has no Stop button, so a loop that checks `monitor.Stop` runs to completion.",
            "The figure is drawn with the plotting builtins (`figure`, `subplot`, `plot`, `legend`, `xlabel`, `ylabel`). The window shows the metric plots; Info values, Status, Progress and elapsed time are kept on the object and not drawn.",
        ]},
    ],
    examples: &[BuiltinExample {
        id: "record-loss", title: "Record a training loss",
        program: "monitor = trainingProgressMonitor(Metrics=\"Loss\",Info=\"Epoch\",XLabel=\"Iteration\");\nfor iteration = 1:3\n    recordMetrics(monitor,iteration,Loss=1/iteration);\n    updateInfo(monitor,Epoch=1);\n    monitor.Progress = 100*iteration/3;\nend\ndisp(size(monitor.MetricData.Loss))",
        display_output: Some("     3     2"), compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(monitor.MetricData.Loss(:,1), [1;2;3])); assert(monitor.Progress == 100); assert(~monitor.Stop);" },
    }],
    example_exemption: None, faqs: &[], links: &[SOURCE], media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SOURCE],
        verification: EVIDENCE,
        notes: &["R2026a trainingProgressMonitor (https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/deep.trainingprogressmonitor.html)."],
    },
    introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};

const METHOD_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    title: None,
    slug: None,
    sections: &[],
    examples: &[],
    example_exemption: Some("The trainingProgressMonitor reference documents its methods."),
    ..MONITOR_DOCUMENTATION
};

const SAMPLE_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("digitTrain4DArrayData"),
    slug: Some("digitTrain4DArrayData"),
    summary: "Synthetic digit-shaped sample data for running the documented deep learning examples.",
    description: "`[XTrain,YTrain,anglesTrain] = digitTrain4DArrayData` returns arrays with the shapes and types of the digit sample data used in the documentation: `XTrain` is 28-by-28-by-1-by-5000 double, `YTrain` is a 5000-by-1 categorical with categories \"0\" to \"9\", and `anglesTrain` is 5000-by-1 double (degrees from -45 to 45).",
    keywords: &["digitTrain4DArrayData", "sample data", "fixture", "deep learning"],
    related: &["arrayDatastore", "minibatchqueue", "trainNetwork"],
    sections: &[BuiltinDocumentationSection { heading: "A fixture, not handwritten digits", paragraphs: &[
        "The digit images ship only with MATLAB. This function is a deterministic fixture: each image of label k has a bright horizontal bar at its own rows plus a small pixel pattern that varies by observation. Examples that train on it run and learn the labels, but accuracies and losses differ from the documented ones.",
    ]}],
    examples: &[BuiltinExample {
        id: "shapes", title: "Load the sample data",
        program: "[XTrain,YTrain,anglesTrain] = digitTrain4DArrayData;\ndisp(size(XTrain))\ndisp(numel(categories(YTrain)))",
        display_output: Some("          28          28           1        5000\n    10"), compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(iscategorical(YTrain)); assert(isequal(size(anglesTrain), [5000 1]));" },
    }],
    example_exemption: None, faqs: &[], links: &[SAMPLE_SOURCE], media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SAMPLE_SOURCE],
        verification: EVIDENCE,
        notes: &["Shapes from the R2026a examples that load digitTrain4DArrayData (https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/minibatchqueue.html)."],
    },
    introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};

const INVALID: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DEEP_LEARNING.PROGRESS_MONITOR_INVALID_INPUT",
    identifier: Some("RunMat:trainingProgressMonitor:InvalidInput"),
    when: "A monitor handle, option, metric or information name, or value is invalid.",
    message: "invalid training progress monitor argument",
};
const SAMPLE_INVALID: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DEEP_LEARNING.SAMPLE_DATA_INVALID_INPUT",
    identifier: Some("RunMat:digitTrain4DArrayData:InvalidInput"),
    when: "More than three outputs are requested.",
    message: "invalid sample data request",
};

const fn parameter(
    name: &'static str,
    arity: BuiltinParamArity,
    description: &'static str,
) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::Any,
        arity,
        default: None,
        description,
    }
}
const MONITOR: BuiltinParamDescriptor = parameter(
    "monitor",
    BuiltinParamArity::Required,
    "Training progress monitor handle.",
);
const PAIRS: BuiltinParamDescriptor = parameter(
    "Name,Value",
    BuiltinParamArity::Variadic,
    "Names and values.",
);
const RECORD_INPUTS: &[BuiltinParamDescriptor] = &[
    MONITOR,
    parameter(
        "step",
        BuiltinParamArity::Required,
        "Custom training loop step value.",
    ),
    PAIRS,
];
const INFO_INPUTS: &[BuiltinParamDescriptor] = &[MONITOR, PAIRS];
const GROUP_INPUTS: &[BuiltinParamDescriptor] = &[
    MONITOR,
    parameter(
        "groupName",
        BuiltinParamArity::Required,
        "Subplot group name.",
    ),
    parameter(
        "metricNames",
        BuiltinParamArity::Required,
        "Metrics in the group.",
    ),
];
const YSCALE_INPUTS: &[BuiltinParamDescriptor] = &[
    MONITOR,
    parameter(
        "name",
        BuiltinParamArity::Required,
        "Metric or subplot group name.",
    ),
    parameter(
        "scale",
        BuiltinParamArity::Required,
        "\"linear\" or \"log\".",
    ),
];
const EXPORT_INPUTS: &[BuiltinParamDescriptor] = &[
    MONITOR,
    parameter("filename", BuiltinParamArity::Required, "Image file name."),
];
const SAMPLE_OUTPUTS: &[BuiltinParamDescriptor] = &[
    parameter(
        "XTrain",
        BuiltinParamArity::Required,
        "28-by-28-by-1-by-5000 images.",
    ),
    parameter("YTrain", BuiltinParamArity::Optional, "Categorical labels."),
    parameter(
        "anglesTrain",
        BuiltinParamArity::Optional,
        "Rotation angles in degrees.",
    ),
];

fn infer_monitor(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let fact = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(TRAINING_PROGRESS_MONITOR_CLASS.owned()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(true),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    );
    crate::catalog::inference::finish_fixed(entry, request, fact, Vec::new())
}

fn infer_none(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_fixed_outputs(entry, request, Vec::new(), Vec::new())
}

fn infer_sample(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let count = request
        .outputs
        .requested
        .known_count()
        .unwrap_or(1)
        .clamp(1, 3);
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![ValueFact::unknown(DynamicReason::RuntimeValue); count],
        Vec::new(),
    )
}

macro_rules! monitor_entry {
    ($constant:ident, $name:literal, $syntax:literal, $inputs:expr, $outputs:expr, $mode:ident, $policy:ident, $documentation:expr, $infer:ident, $errors:expr) => {
        pub(super) const $constant: BuiltinCatalogEntry = BuiltinCatalogEntry {
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            identity: BuiltinCatalogIdentity { name: $name },
            documentation: $documentation,
            descriptor: &BuiltinDescriptor {
                signatures: &[BuiltinSignatureDescriptor {
                    label: $syntax,
                    inputs: $inputs,
                    outputs: $outputs,
                }],
                output_mode: BuiltinOutputMode::$mode,
                completion_policy: BuiltinCompletionPolicy::$policy,
                errors: $errors,
            },
            contract: BuiltinContractDeclaration {
                inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
                    $infer as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
                )),
                ..QUEUE.contract
            },
            ..QUEUE
        };
    };
}

monitor_entry!(
    MONITOR_ENTRY,
    "trainingProgressMonitor",
    "monitor = trainingProgressMonitor(Name=Value)",
    &[PAIRS],
    &[MONITOR],
    Fixed,
    Public,
    MONITOR_DOCUMENTATION,
    infer_monitor,
    &[INVALID]
);
monitor_entry!(
    RECORD_METRICS,
    "recordMetrics",
    "recordMetrics(monitor,step,Name=Value)",
    RECORD_INPUTS,
    &[],
    Fixed,
    MethodOnly,
    METHOD_DOCUMENTATION,
    infer_none,
    &[INVALID]
);
monitor_entry!(
    UPDATE_INFO,
    "updateInfo",
    "updateInfo(monitor,Name=Value)",
    INFO_INPUTS,
    &[],
    Fixed,
    MethodOnly,
    METHOD_DOCUMENTATION,
    infer_none,
    &[INVALID]
);
monitor_entry!(
    GROUP_SUB_PLOT,
    "groupSubPlot",
    "groupSubPlot(monitor,groupName,metricNames)",
    GROUP_INPUTS,
    &[],
    Fixed,
    MethodOnly,
    METHOD_DOCUMENTATION,
    infer_none,
    &[INVALID]
);
monitor_entry!(
    MONITOR_YSCALE,
    "__trainingProgressMonitor_yscale",
    "yscale(monitor,name,scale)",
    YSCALE_INPUTS,
    &[],
    Fixed,
    MethodOnly,
    METHOD_DOCUMENTATION,
    infer_none,
    &[INVALID]
);
monitor_entry!(
    EXPORT_PLOT,
    "exportPlotAsImage",
    "exportPlotAsImage(monitor,filename)",
    EXPORT_INPUTS,
    &[],
    Fixed,
    MethodOnly,
    METHOD_DOCUMENTATION,
    infer_none,
    &[INVALID]
);
const SETTER_INPUTS: &[BuiltinParamDescriptor] = &[
    MONITOR,
    parameter("value", BuiltinParamArity::Required, "New property value."),
];
const STOP_INPUTS: &[BuiltinParamDescriptor] = &[
    parameter("source", BuiltinParamArity::Required, "The Stop button."),
    parameter("event", BuiltinParamArity::Required, "Callback event data."),
];

macro_rules! setter_entry {
    ($constant:ident, $name:literal, $syntax:literal) => {
        monitor_entry!(
            $constant,
            $name,
            $syntax,
            SETTER_INPUTS,
            &[MONITOR],
            Fixed,
            MethodOnly,
            METHOD_DOCUMENTATION,
            infer_monitor,
            &[INVALID]
        );
    };
}

setter_entry!(
    SET_METRICS,
    "__trainingProgressMonitor_set_Metrics",
    "monitor.Metrics = value"
);
setter_entry!(
    SET_INFO,
    "__trainingProgressMonitor_set_Info",
    "monitor.Info = value"
);
setter_entry!(
    SET_VISIBLE,
    "__trainingProgressMonitor_set_Visible",
    "monitor.Visible = value"
);
setter_entry!(
    SET_PROGRESS,
    "__trainingProgressMonitor_set_Progress",
    "monitor.Progress = value"
);
setter_entry!(
    SET_STATUS,
    "__trainingProgressMonitor_set_Status",
    "monitor.Status = value"
);
setter_entry!(
    SET_XLABEL,
    "__trainingProgressMonitor_set_XLabel",
    "monitor.XLabel = value"
);
monitor_entry!(
    STOP_CALLBACK,
    "__trainingProgressMonitor_stop",
    "__trainingProgressMonitor_stop(source,event)",
    STOP_INPUTS,
    &[],
    Fixed,
    MethodOnly,
    METHOD_DOCUMENTATION,
    infer_none,
    &[INVALID]
);
monitor_entry!(
    DIGIT_TRAIN,
    "digitTrain4DArrayData",
    "[XTrain,YTrain,anglesTrain] = digitTrain4DArrayData",
    &[],
    SAMPLE_OUTPUTS,
    ByRequestedOutputCount,
    Public,
    SAMPLE_DOCUMENTATION,
    infer_sample,
    &[SAMPLE_INVALID]
);
