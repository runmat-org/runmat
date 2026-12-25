//! Testing objects and diagnostic recording; the generated testing parent owns composition.

use crate::*;
use runmat_types::{CallInference, CallRequest, EffectKind, ExecutionStackRequirement};

mod documentation;
mod inference;
#[cfg(test)]
mod tests;

const TEST_CASE_INPUTS: &[BuiltinParamDescriptor] = &[];
const TEXT_INPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "diagnosticText",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "One host string scalar or character row.",
}];
const LOG_INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "testCase",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "A TestCase object or subclass.",
    },
    BuiltinParamDescriptor {
        name: "diagnostic",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Host scalar text or a Diagnostic object.",
    },
];
const LOG_VERBOSE_INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "testCase",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "A TestCase object or subclass.",
    },
    BuiltinParamDescriptor {
        name: "verbosity",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Numeric scalar level 1 to 4, the matching matlab.automation.Verbosity member, or its name.",
    },
    BuiltinParamDescriptor {
        name: "diagnostic",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Host scalar text or a Diagnostic object.",
    },
];
const OBJECT_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "object",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Testing object with its concrete runtime class.",
}];
const TEST_CASE_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "testCase = matlab.unittest.TestCase()",
    inputs: TEST_CASE_INPUTS,
    outputs: OBJECT_OUTPUT,
}];
const STRING_DIAGNOSTIC_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "diagnostic = matlab.unittest.diagnostics.StringDiagnostic(diagnosticText)",
    inputs: TEXT_INPUT,
    outputs: OBJECT_OUTPUT,
}];
const FIGURE_DIAGNOSTIC_INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "figure",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "A live Figure from figure or uifigure.",
    },
    BuiltinParamDescriptor::option_name(
        "name1",
        "Formats or Prefix. Defaults to FIG and PNG with prefix Figure_.",
    ),
    BuiltinParamDescriptor::option_value("value1"),
    BuiltinParamDescriptor::option_name(
        "name2",
        "Formats or Prefix. Defaults to FIG and PNG with prefix Figure_.",
    ),
    BuiltinParamDescriptor::option_value("value2"),
];
pub const FIGURE_DIAGNOSTIC_OUTPUT_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TESTING.FIGURE_DIAGNOSTIC_OUTPUT",
    identifier: Some("RunMat:Testing:TooManyFigureDiagnosticOutputs"),
    when: "The caller requests more than one output.",
    message: "FigureDiagnostic returns at most one diagnostic handle",
};
const FIGURE_DIAGNOSTIC_UNAVAILABLE: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TESTING.FIGURE_DIAGNOSTIC_UNAVAILABLE",
    identifier: Some("RunMat:Testing:FigureDiagnosticUnavailable"),
    when: "The Runtime was built without plotting support.",
    message: "FigureDiagnostic requires the plot-core runtime feature",
};
pub const FIGURE_DIAGNOSTIC_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "diagnostic = matlab.unittest.diagnostics.FigureDiagnostic(figure)",
            inputs: FIGURE_DIAGNOSTIC_INPUTS.split_at(1).0,
            outputs: OBJECT_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "diagnostic = matlab.unittest.diagnostics.FigureDiagnostic(figure, Name, Value)",
            inputs: FIGURE_DIAGNOSTIC_INPUTS.split_at(3).0,
            outputs: OBJECT_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "diagnostic = matlab.unittest.diagnostics.FigureDiagnostic(figure, Name1, Value1, Name2, Value2)",
            inputs: FIGURE_DIAGNOSTIC_INPUTS.split_at(5).0,
            outputs: OBJECT_OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.TESTING.FIGURE_DIAGNOSTIC_INPUT",
            identifier: Some("RunMat:Testing:InvalidFigureDiagnostic"),
            when: "The input is not a live Figure, options are invalid, or no invocation owns the diagnostic.",
            message: "FigureDiagnostic requires one live Figure and valid format and prefix options",
        },
        FIGURE_DIAGNOSTIC_OUTPUT_ERROR,
        FIGURE_DIAGNOSTIC_UNAVAILABLE,
    ],
};
pub const DIAGNOSE_FIGURE_OUTPUT_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TESTING.DIAGNOSE_OUTPUT",
    identifier: Some("RunMat:Testing:TooManyDiagnoseOutputs"),
    when: "The caller requests an explicit result.",
    message: "diagnose updates its handle and does not return a value",
};
pub const DIAGNOSE_FIGURE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "diagnose(diagnostic)",
        inputs: &[BuiltinParamDescriptor {
            name: "diagnostic",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "A live FigureDiagnostic handle.",
        }],
        outputs: &[],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[DIAGNOSE_FIGURE_OUTPUT_ERROR, FIGURE_DIAGNOSTIC_UNAVAILABLE],
};
const LOG_SIGNATURES: &[BuiltinSignatureDescriptor] = &[
    BuiltinSignatureDescriptor {
        label: "log(testCase, diagnostic)",
        inputs: LOG_INPUTS,
        outputs: &[],
    },
    BuiltinSignatureDescriptor {
        label: "log(testCase, verbosity, diagnostic)",
        inputs: LOG_VERBOSE_INPUTS,
        outputs: &[],
    },
];

const TEST_CASE_ERRORS: &[BuiltinErrorDescriptor] = &[BuiltinErrorDescriptor {
    code: "RM.TESTING.TEST_CASE_INPUT",
    identifier: Some("RunMat:Testing:InvalidInput"),
    when: "The direct constructor receives an argument.",
    message: "matlab.unittest.TestCase: too many input arguments",
}];
const DIAGNOSTIC_ERRORS: &[BuiltinErrorDescriptor] = &[BuiltinErrorDescriptor {
    code: "RM.TESTING.STRING_DIAGNOSTIC_INPUT",
    identifier: Some("RunMat:Testing:InvalidDiagnostic"),
    when: "The input is not one host string scalar or character row.",
    message: "StringDiagnostic: expected scalar text",
}];
pub const TEST_CASE_LOG_OUTPUT_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TESTING.LOG_OUTPUT",
    identifier: Some("RunMat:Testing:TooManyLogOutputs"),
    when: "The caller requests an explicit result.",
    message: "TestCase.log does not return a value",
};
const LOG_ERRORS: &[BuiltinErrorDescriptor] = &[BuiltinErrorDescriptor {
    code: "RM.TESTING.LOG_INPUT", identifier: Some("RunMat:Testing:InvalidDiagnostic"),
    when: "The call has an invalid receiver, arity, verbosity, diagnostic, or no active test context.",
    message: "log requires a TestCase, valid verbosity, and a supported diagnostic in an active test context",
}, TEST_CASE_LOG_OUTPUT_ERROR];

pub const TEST_CASE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: TEST_CASE_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: TEST_CASE_ERRORS,
};
pub const STRING_DIAGNOSTIC_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: STRING_DIAGNOSTIC_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: DIAGNOSTIC_ERRORS,
};
pub const TEST_CASE_LOG_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: LOG_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: LOG_ERRORS,
};

const ON_FAILURE_INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "testCase",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "The TestCase selected for this test invocation.",
    },
    BuiltinParamDescriptor {
        name: "diagnostic",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description:
            "Text, a string array, a function handle, StringDiagnostic, or FigureDiagnostic.",
    },
    BuiltinParamDescriptor::option_name(
        "name1",
        "Optional IncludingAssumptionFailures logical control.",
    ),
    BuiltinParamDescriptor::option_value("value1"),
];
pub const TEST_CASE_ON_FAILURE_OUTPUT_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TESTING.ON_FAILURE_OUTPUTS",
    identifier: Some("RunMat:Testing:TooManyFailureDiagnosticOutputs"),
    when: "The caller requests an explicit result.",
    message: "onFailure does not return a value",
};
pub const TEST_CASE_ON_FAILURE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "onFailure(testCase, diagnostic)",
            inputs: ON_FAILURE_INPUTS.split_at(2).0,
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "onFailure(testCase, diagnostic, 'IncludingAssumptionFailures', flag)",
            inputs: ON_FAILURE_INPUTS.split_at(4).0,
            outputs: &[],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.TESTING.ON_FAILURE_INPUT",
            identifier: Some("RunMat:Testing:InvalidFailureDiagnostic"),
            when: "The receiver, arguments, or diagnostic budget cannot be admitted.",
            message: "onFailure requires a selected TestCase and supported failure diagnostics",
        },
        TEST_CASE_ON_FAILURE_OUTPUT_ERROR,
    ],
};

const RECORDS_INPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "records",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Builtin DiagnosticRecord objects returned by a test runner.",
}];
pub const DIAGNOSTIC_RECORD_SELECTION_OUTPUT_ERROR: BuiltinErrorDescriptor =
    BuiltinErrorDescriptor {
        code: "RM.TESTING.RECORD_SELECTION_OUTPUT",
        identifier: Some("RunMat:Testing:TooManyRecordSelectionOutputs"),
        when: "The caller requests more than one output.",
        message: "DiagnosticRecord selection returns at most one array",
    };

const PLACEMENT: BuiltinPlacementContract = BuiltinPlacementContract {
    preparation: BuiltinOperandPreparation::RuntimeOwned,
    portability: BuiltinPortability::NativeAndWasm,
    accelerator: BuiltinAcceleratorPolicy::Forbidden,
    residency: BuiltinResidencyPolicy::Host,
    fusion: BuiltinFusionPolicy::Boundary,
    distributed: BuiltinDistributedPolicy::Unsupported,
};
const LINK: BuiltinLinkContract = BuiltinLinkContract {
    reachability: BuiltinReachability::Always,
    policy: BuiltinLinkPolicy::PortableRuntime,
    execution_stack: ExecutionStackRequirement::Any,
    artifact_dependencies: &[],
};

struct EntryDefinition {
    provenance: BuiltinCatalogProvenance,
    name: &'static str,
    category: &'static str,
    docs: BuiltinDocumentation,
    descriptor: &'static BuiltinDescriptor,
    infer: fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
    effects: &'static [EffectKind],
    purity: BuiltinPurity,
}

const fn entry(definition: EntryDefinition) -> BuiltinCatalogEntry {
    let EntryDefinition {
        provenance,
        name,
        category,
        docs,
        descriptor,
        infer,
        effects,
        purity,
    } = definition;
    BuiltinCatalogEntry {
        audience: crate::BuiltinCatalogAudience::Public,
        provenance,
        identity: BuiltinCatalogIdentity { name },
        category,
        documentation: docs,
        descriptor,
        contract: BuiltinContractDeclaration {
            maturity: BuiltinContractMaturity::Complete,
            inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
            compatibility: BuiltinCompatibility::Matlab,
            async_behavior: BuiltinAsyncBehavior::NeverSuspends,
            purity,
            semantic_kind: BuiltinSemanticKind::General,
            workspace_effect: None,
            environment_effect: None,
            effects,
            capabilities: &[],
        },
        placement: PLACEMENT,
        link: LINK,
        bindings: &REQUIRED_DEFAULT_BINDING,
        extensions: &[],
        integer_capabilities: &[],
        integer_audit: None,
        suppress_auto_output: false,
    }
}

pub const TEST_CASE_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    name: "matlab.unittest.TestCase",
    category: "testing",
    docs: documentation::TEST_CASE,
    descriptor: &TEST_CASE_DESCRIPTOR,
    infer: inference::test_case,
    effects: &[EffectKind::MayThrow],
    purity: BuiltinPurity::Pure,
});
pub const STRING_DIAGNOSTIC_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    name: "matlab.unittest.diagnostics.StringDiagnostic",
    category: "testing/diagnostics",
    docs: documentation::STRING_DIAGNOSTIC,
    descriptor: &STRING_DIAGNOSTIC_DESCRIPTOR,
    infer: inference::string_diagnostic,
    effects: &[EffectKind::MayThrow],
    purity: BuiltinPurity::Pure,
});
pub const FIGURE_DIAGNOSTIC_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    name: "matlab.unittest.diagnostics.FigureDiagnostic",
    category: "testing/diagnostics",
    docs: documentation::FIGURE_DIAGNOSTIC,
    descriptor: &FIGURE_DIAGNOSTIC_DESCRIPTOR,
    infer: inference::figure_diagnostic,
    effects: &[EffectKind::UserInterface, EffectKind::MayThrow],
    purity: BuiltinPurity::DeterministicReadOnly,
});
pub const DIAGNOSE_FIGURE_CATALOG_ENTRY: BuiltinCatalogEntry = {
    let mut diagnose = entry(EntryDefinition {
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        name: "matlab.unittest.diagnostics.FigureDiagnostic.diagnose",
        category: "testing/diagnostics",
        docs: documentation::DIAGNOSE_FIGURE,
        descriptor: &DIAGNOSE_FIGURE_DESCRIPTOR,
        infer: inference::diagnose_figure,
        effects: &[
            EffectKind::EnvironmentRead,
            EffectKind::FilesystemWrite,
            EffectKind::UserInterface,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        purity: BuiltinPurity::Impure,
    });
    diagnose.contract.async_behavior = BuiltinAsyncBehavior::MaySuspend;
    diagnose
};
pub const TEST_CASE_LOG_CATALOG_ENTRY: BuiltinCatalogEntry = {
    let mut log = entry(EntryDefinition {
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        name: "matlab.unittest.TestCase.log",
        category: "testing/diagnostics",
        docs: documentation::LOG,
        descriptor: &TEST_CASE_LOG_DESCRIPTOR,
        infer: inference::log,
        effects: &[
            EffectKind::EnvironmentWrite,
            EffectKind::FilesystemWrite,
            EffectKind::Clock,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        purity: BuiltinPurity::Impure,
    });
    log.contract.async_behavior = BuiltinAsyncBehavior::MaySuspend;
    log
};
pub const TEST_CASE_ON_FAILURE_CATALOG_ENTRY: BuiltinCatalogEntry = {
    let mut on_failure = entry(EntryDefinition {
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        name: "matlab.unittest.TestCase.onFailure",
        category: "testing/diagnostics",
        docs: documentation::ON_FAILURE,
        descriptor: &TEST_CASE_ON_FAILURE_DESCRIPTOR,
        infer: inference::on_failure,
        effects: &[EffectKind::EnvironmentWrite, EffectKind::MayThrow],
        purity: BuiltinPurity::Impure,
    });
    on_failure.contract.maturity = BuiltinContractMaturity::Incomplete;
    on_failure.suppress_auto_output = true;
    on_failure
};

macro_rules! record_selection {
    ($catalog:ident, $descriptor:ident, $name:literal, $description:literal, $doc:literal) => {
        pub const $descriptor: BuiltinDescriptor = BuiltinDescriptor {
            signatures: &[BuiltinSignatureDescriptor {
                label: concat!("selectedRecords = ", $name, "(records)"),
                inputs: RECORDS_INPUT,
                outputs: OBJECT_OUTPUT,
            }],
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: BuiltinCompletionPolicy::MethodOnly,
            errors: &[
                BuiltinErrorDescriptor {
                    code: "RM.TESTING.RECORD_SELECTION_INPUT",
                    identifier: Some("RunMat:Testing:InvalidDiagnosticRecords"),
                    when: "The receiver is not a builtin DiagnosticRecord value or array.",
                    message: "expected builtin DiagnosticRecord objects",
                },
                DIAGNOSTIC_RECORD_SELECTION_OUTPUT_ERROR,
            ],
        };
        pub const $catalog: BuiltinCatalogEntry = entry(EntryDefinition {
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            name: concat!("matlab.unittest.plugins.diagnosticrecord.DiagnosticRecord.", $name),
            category: "testing/diagnostics",
            docs: documentation::record_selection(
                concat!("matlab.unittest.plugins.diagnosticrecord.DiagnosticRecord.", $name),
                $description,
                &[BuiltinDocumentationLink {
                    label: "MATLAB DiagnosticRecord selector",
                    target: BuiltinDocumentationLinkTarget::External(concat!(
                        "https://www.mathworks.com/help/matlab/ref/matlab.unittest.plugins.diagnosticrecord.diagnosticrecord.",
                        $doc, ".html"
                    )),
                }],
            ),
            descriptor: &$descriptor,
            infer: inference::select_records,
            effects: &[EffectKind::MayThrow],
            purity: BuiltinPurity::Pure,
        });
    };
}

record_selection!(
    SELECT_FAILED_RECORDS,
    SELECT_FAILED_RECORDS_DESCRIPTOR,
    "selectFailed",
    "Return records for verification or assertion failures and uncaught exceptions.",
    "selectfailed"
);
record_selection!(SELECT_INCOMPLETE_RECORDS, SELECT_INCOMPLETE_RECORDS_DESCRIPTOR, "selectIncomplete",
    "Return records for incomplete tests caused by failed assumptions, assertions, or uncaught exceptions.", "selectincomplete");
record_selection!(
    SELECT_LOGGED_RECORDS,
    SELECT_LOGGED_RECORDS_DESCRIPTOR,
    "selectLogged",
    "Return records for logged diagnostics.",
    "selectlogged"
);
record_selection!(
    SELECT_PASSED_RECORDS,
    SELECT_PASSED_RECORDS_DESCRIPTOR,
    "selectPassed",
    "Return records for passing qualifications when those events were recorded.",
    "selectpassed"
);

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &TEST_CASE_CATALOG_ENTRY,
    &STRING_DIAGNOSTIC_CATALOG_ENTRY,
    &FIGURE_DIAGNOSTIC_CATALOG_ENTRY,
    &DIAGNOSE_FIGURE_CATALOG_ENTRY,
    &TEST_CASE_LOG_CATALOG_ENTRY,
    &TEST_CASE_ON_FAILURE_CATALOG_ENTRY,
    &SELECT_FAILED_RECORDS,
    &SELECT_INCOMPLETE_RECORDS,
    &SELECT_LOGGED_RECORDS,
    &SELECT_PASSED_RECORDS,
];
