//! Plugin constructor descriptors and catalog identities.
use super::{documentation, inference};
use crate::*;
use runmat_types::{CallInference, CallRequest, EffectKind, ExecutionStackRequirement};

const NO_INPUTS: &[BuiltinParamDescriptor] = &[];
const FOLDER_INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "folder",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description:
            "At least one nonempty host string scalar, character row, or string array of folders.",
    },
    BuiltinParamDescriptor {
        name: "additionalFoldersOrOptions",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Further folders or the supported 'IncludingSubfolders' name-value pair.",
    },
];
const OBJECT_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "plugin",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A scalar plugin object of the declared concrete class.",
}];
const BASE_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "plugin = matlab.unittest.plugins.TestRunnerPlugin()",
    inputs: NO_INPUTS,
    outputs: OBJECT_OUTPUT,
}];
const COVERAGE_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "plugin = matlab.unittest.plugins.CodeCoveragePlugin.forFolder(folder, ...)",
    inputs: FOLDER_INPUTS,
    outputs: OBJECT_OUTPUT,
}];
const BASE_ERRORS: &[BuiltinErrorDescriptor] = &[BuiltinErrorDescriptor {
    code: "RM.TESTING.PLUGIN_ARITY",
    identifier: Some("RunMat:Testing:InvalidPlugin"),
    when: "The TestRunnerPlugin constructor receives any input.",
    message: "TestRunnerPlugin: too many input arguments",
}];
const COVERAGE_ERRORS: &[BuiltinErrorDescriptor] = &[
    BuiltinErrorDescriptor {
        code: "RM.TESTING.COVERAGE_PLUGIN_INPUT",
        identifier: Some("RunMat:Testing:InvalidPlugin"),
        when: "No nonempty folder is supplied, a folder is not supported host text, or IncludingSubfolders is absent or not scalar logical or numeric 0/1.",
        message: "CodeCoveragePlugin.forFolder requires supported nonempty folders and a valid IncludingSubfolders option",
    },
    BuiltinErrorDescriptor {
        code: "RM.TESTING.COVERAGE_UNSUPPORTED_OPTION",
        identifier: Some("RunMat:Testing:UnsupportedPluginOption"),
        when: "Producing, MetricLevel, or Filter appears after a folder.",
        message: "CodeCoveragePlugin.forFolder does not support that option",
    },
];

pub const TEST_RUNNER_PLUGIN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: BASE_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: BASE_ERRORS,
};
pub const CODE_COVERAGE_FOR_FOLDER_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: COVERAGE_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: COVERAGE_ERRORS,
};

const XML_INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "filename",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Text filename ending in .xml, resolved when the suite runs.",
    },
    BuiltinParamDescriptor::option_name(
        "name1",
        "Optional OutputDetail name-value pair; the default level is Detailed.",
    ),
    BuiltinParamDescriptor::option_value("value1"),
];
pub const STOP_PLUGIN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "plugin = matlab.unittest.plugins.StopOnFailuresPlugin()",
        inputs: NO_INPUTS,
        outputs: OBJECT_OUTPUT,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[crate::TEST_RUNNER_ERROR_TOO_MANY_OUTPUTS],
};
pub const STOP_PLUGIN_CATALOG_ENTRY: BuiltinCatalogEntry = {
    let mut stop = entry(
        "matlab.unittest.plugins.StopOnFailuresPlugin",
        documentation::STOP_PLUGIN,
        &STOP_PLUGIN_DESCRIPTOR,
        inference::stop_plugin,
    );
    stop.contract.async_behavior = BuiltinAsyncBehavior::MaySuspend;
    stop.contract.effects = &[EffectKind::MaySuspend, EffectKind::MayThrow];
    stop
};
pub const TAP_PLUGIN_12_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "plugin = matlab.unittest.plugins.TAPPlugin.producingOriginalFormat()",
        inputs: NO_INPUTS,
        outputs: OBJECT_OUTPUT,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[crate::TEST_RUNNER_ERROR_TOO_MANY_OUTPUTS],
};
pub const TAP_PLUGIN_12_CATALOG_ENTRY: BuiltinCatalogEntry = {
    let mut tap = entry(
        "matlab.unittest.plugins.TAPPlugin.producingOriginalFormat",
        documentation::TAP_PLUGIN_12,
        &TAP_PLUGIN_12_DESCRIPTOR,
        inference::tap_plugin,
    );
    tap.contract.async_behavior = BuiltinAsyncBehavior::MaySuspend;
    tap.contract.effects = &[EffectKind::MaySuspend, EffectKind::MayThrow];
    tap
};
pub const TAP_PLUGIN_13_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "plugin = matlab.unittest.plugins.TAPPlugin.producingVersion13()",
        inputs: NO_INPUTS,
        outputs: OBJECT_OUTPUT,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[crate::TEST_RUNNER_ERROR_TOO_MANY_OUTPUTS],
};
pub const TAP_PLUGIN_13_CATALOG_ENTRY: BuiltinCatalogEntry = {
    let mut tap = entry(
        "matlab.unittest.plugins.TAPPlugin.producingVersion13",
        documentation::TAP_PLUGIN_13,
        &TAP_PLUGIN_13_DESCRIPTOR,
        inference::tap_plugin,
    );
    tap.contract.async_behavior = BuiltinAsyncBehavior::MaySuspend;
    tap.contract.effects = &[EffectKind::MaySuspend, EffectKind::MayThrow];
    tap
};
pub const XML_PLUGIN_FOR_JUNIT_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "plugin = matlab.unittest.plugins.XMLPlugin.producingJUnitFormat(filename)",
            inputs: XML_INPUTS.split_at(1).0,
            outputs: OBJECT_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "plugin = matlab.unittest.plugins.XMLPlugin.producingJUnitFormat(filename, 'OutputDetail', detail)",
            inputs: XML_INPUTS.split_at(3).0,
            outputs: OBJECT_OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.TESTING.XML_PLUGIN_INPUT",
            identifier: Some("RunMat:Testing:InvalidXmlPlugin"),
            when: "The filename or OutputDetail arguments are invalid.",
            message: "expected an XML filename and optional OutputDetail",
        },
        crate::TEST_RUNNER_ERROR_TOO_MANY_OUTPUTS,
    ],
};

const RECORDING_INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor::option_name(
        "name1",
        "Optional IncludingPassingDiagnostics, OutputDetail, and LoggingLevel pairs.",
    ),
    BuiltinParamDescriptor::option_value("value1"),
    BuiltinParamDescriptor::option_name(
        "name2",
        "Optional IncludingPassingDiagnostics, OutputDetail, and LoggingLevel pairs.",
    ),
    BuiltinParamDescriptor::option_value("value2"),
    BuiltinParamDescriptor::option_name(
        "name3",
        "Optional IncludingPassingDiagnostics, OutputDetail, and LoggingLevel pairs.",
    ),
    BuiltinParamDescriptor::option_value("value3"),
];
pub const DIAGNOSTICS_RECORDING_PLUGIN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "plugin = matlab.unittest.plugins.DiagnosticsRecordingPlugin()",
            inputs: RECORDING_INPUTS.split_at(0).0,
            outputs: OBJECT_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "plugin = matlab.unittest.plugins.DiagnosticsRecordingPlugin(Name1, Value1)",
            inputs: RECORDING_INPUTS.split_at(2).0,
            outputs: OBJECT_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "plugin = matlab.unittest.plugins.DiagnosticsRecordingPlugin(Name1, Value1, Name2, Value2)",
            inputs: RECORDING_INPUTS.split_at(4).0,
            outputs: OBJECT_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "plugin = matlab.unittest.plugins.DiagnosticsRecordingPlugin(Name1, Value1, Name2, Value2, Name3, Value3)",
            inputs: RECORDING_INPUTS.split_at(6).0,
            outputs: OBJECT_OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.TESTING.RECORDING_PLUGIN_INPUT",
            identifier: Some("RunMat:Testing:InvalidRecordingPlugin"),
            when: "The diagnostic recording options are invalid.",
            message: "expected supported name-value diagnostics recording options",
        },
        crate::TEST_RUNNER_ERROR_TOO_MANY_OUTPUTS,
    ],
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

const fn entry(
    name: &'static str,
    docs: BuiltinDocumentation,
    descriptor: &'static BuiltinDescriptor,
    infer: fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
) -> BuiltinCatalogEntry {
    BuiltinCatalogEntry {
        audience: crate::BuiltinCatalogAudience::Public,
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        identity: BuiltinCatalogIdentity { name },
        category: "testing/plugins",
        documentation: docs,
        descriptor,
        contract: BuiltinContractDeclaration {
            maturity: BuiltinContractMaturity::Incomplete,
            inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
            compatibility: BuiltinCompatibility::Matlab,
            async_behavior: BuiltinAsyncBehavior::NeverSuspends,
            purity: BuiltinPurity::Pure,
            semantic_kind: BuiltinSemanticKind::General,
            workspace_effect: None,
            environment_effect: None,
            effects: &[EffectKind::MayThrow],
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

pub const TEST_RUNNER_PLUGIN_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.unittest.plugins.TestRunnerPlugin",
    documentation::TEST_RUNNER_PLUGIN,
    &TEST_RUNNER_PLUGIN_DESCRIPTOR,
    inference::test_runner_plugin,
);
pub const CODE_COVERAGE_FOR_FILE_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.unittest.plugins.CodeCoveragePlugin.forFile",
    documentation::CODE_COVERAGE_FOR_FILE,
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "plugin = matlab.unittest.plugins.CodeCoveragePlugin.forFile(file)",
            inputs: &[BuiltinParamDescriptor {
                name: "file",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "File name, string array or cell array of character vectors.",
            }],
            outputs: OBJECT_OUTPUT,
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &[BuiltinErrorDescriptor {
            code: "RM.TESTING.COVERAGE_FILES",
            identifier: Some("RunMat:Testing:InvalidPlugin"),
            when: "The file list is empty or invalid.",
            message: "Expected source file names.",
        }],
    },
    inference::code_coverage_for_file,
);
pub const CODE_COVERAGE_FOR_FOLDER_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.unittest.plugins.CodeCoveragePlugin.forFolder",
    documentation::CODE_COVERAGE_FOR_FOLDER,
    &CODE_COVERAGE_FOR_FOLDER_DESCRIPTOR,
    inference::code_coverage_for_folder,
);
pub const XML_PLUGIN_FOR_JUNIT_CATALOG_ENTRY: BuiltinCatalogEntry = {
    let mut xml = entry(
        "matlab.unittest.plugins.XMLPlugin.producingJUnitFormat",
        documentation::XML_PLUGIN_FOR_JUNIT,
        &XML_PLUGIN_FOR_JUNIT_DESCRIPTOR,
        inference::xml_plugin_for_junit,
    );
    xml.contract.async_behavior = BuiltinAsyncBehavior::MaySuspend;
    xml.contract.effects = &[EffectKind::MaySuspend, EffectKind::MayThrow];
    xml
};

pub const DIAGNOSTICS_RECORDING_PLUGIN_CATALOG_ENTRY: BuiltinCatalogEntry = {
    let mut recording = entry(
        "matlab.unittest.plugins.DiagnosticsRecordingPlugin",
        documentation::DIAGNOSTICS_RECORDING_PLUGIN,
        &DIAGNOSTICS_RECORDING_PLUGIN_DESCRIPTOR,
        inference::diagnostics_recording_plugin,
    );
    recording.contract.async_behavior = BuiltinAsyncBehavior::MaySuspend;
    recording.contract.effects = &[EffectKind::MaySuspend, EffectKind::MayThrow];
    recording
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &TEST_RUNNER_PLUGIN_CATALOG_ENTRY,
    &CODE_COVERAGE_FOR_FOLDER_CATALOG_ENTRY,
    &CODE_COVERAGE_FOR_FILE_CATALOG_ENTRY,
    &STOP_PLUGIN_CATALOG_ENTRY,
    &TAP_PLUGIN_12_CATALOG_ENTRY,
    &TAP_PLUGIN_13_CATALOG_ENTRY,
    &XML_PLUGIN_FOR_JUNIT_CATALOG_ENTRY,
    &DIAGNOSTICS_RECORDING_PLUGIN_CATALOG_ENTRY,
];
