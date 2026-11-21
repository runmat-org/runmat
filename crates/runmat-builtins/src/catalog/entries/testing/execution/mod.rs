//! Function-test discovery and runner execution contracts.
//! The generated testing parent owns composition.

use crate::*;
use runmat_types::{
    CallInference, CallRequest, CapabilityRequirement, EffectKind, ExecutionStackRequirement,
};

mod documentation;
mod inference;
#[cfg(test)]
mod tests;

const HANDLES: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "functions",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Cell array of named local function handles, normally from localfunctions.",
}];
const OPTION_PAIRS: BuiltinParamDescriptor = BuiltinParamDescriptor { name: "nameValue", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Variadic, default: None, description: "Optional OutputDetail and LoggingLevel pairs. Use a numeric level from 0 to 4, its name, or a Verbosity member." };
const OPTIONS: &[BuiltinParamDescriptor] = &[OPTION_PAIRS];
const PRESET_OPTIONS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "preset",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Use minimal for a silent runner or textoutput for console reporting.",
    },
    OPTION_PAIRS,
];
const RUNNER_AND_PLUGIN: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "runner",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "TestRunner handle object.",
    },
    BuiltinParamDescriptor {
        name: "plugin",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "TestRunnerPlugin object or subclass.",
    },
];
const SUITE_INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "suite",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "TestSuite selection resolved by the active Core test executor.",
};
const RUNNER_AND_SUITE: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "runner",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "TestRunner handle object.",
    },
    SUITE_INPUT,
];
const SUITE_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "suite",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "TestSuite scalar or row array containing functions whose names begin with test.",
}];
const RUNNER_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "runner",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "TestRunner handle for the selected test configuration.",
}];
const RESULT_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "results",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Structured TestResult scalar or row array, one element per executed test.",
}];

pub const FUNCTIONTESTS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "suite = functiontests(functions)",
        inputs: HANDLES,
        outputs: SUITE_OUTPUT,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM.TESTING.FUNCTIONTESTS_INPUT",
        identifier: Some("RunMat:functiontests:InvalidInput"),
        when: "Input is not a cell array or any element is not a named function handle.",
        message: "functiontests requires a cell array of named function handles",
    }],
};
pub const TEST_RUNNER_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TESTING.RUNNER_OUTPUTS",
    identifier: Some("RunMat:Testing:TooManyRunnerOutputs"),
    when: "More than one output is requested from a TestRunner constructor.",
    message: "a TestRunner constructor returns at most one output",
};

pub const WITH_TEXT_OUTPUT_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "runner = matlab.unittest.TestRunner.withTextOutput(nameValue...)",
        inputs: OPTIONS,
        outputs: RUNNER_OUTPUT,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[
        TEST_RUNNER_ERROR_TOO_MANY_OUTPUTS,
        BuiltinErrorDescriptor {
            code: "RM.TESTING.RUNNER_OPTIONS",
            identifier: Some("RunMat:Testing:InvalidRunner"),
            when: "The number of option arguments is odd or runner allocation fails.",
            message: "TestRunner.withTextOutput options must be name-value pairs",
        },
        BuiltinErrorDescriptor {
            code: "RM.TESTING.UNSUPPORTED_RUNNER_OPTION",
            identifier: Some("RunMat:Testing:UnsupportedRunnerOption"),
            when: "The name is not OutputDetail or LoggingLevel.",
            message: "expected OutputDetail or LoggingLevel",
        },
    ],
};
pub const WITH_NO_PLUGINS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "runner = matlab.unittest.TestRunner.withNoPlugins()",
        inputs: &[],
        outputs: RUNNER_OUTPUT,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[TEST_RUNNER_ERROR_TOO_MANY_OUTPUTS],
};
pub const WITH_DEFAULT_PLUGINS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "runner = matlab.unittest.TestRunner.withDefaultPlugins(nameValue...)",
        inputs: OPTIONS,
        outputs: RUNNER_OUTPUT,
    }],
    ..WITH_TEXT_OUTPUT_DESCRIPTOR
};
pub const TESTRUNNER_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "runner = testrunner(nameValue...)",
            inputs: OPTIONS,
            outputs: RUNNER_OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "runner = testrunner(preset, nameValue...)",
            inputs: PRESET_OPTIONS,
            outputs: RUNNER_OUTPUT,
        },
    ],
    completion_policy: BuiltinCompletionPolicy::Public,
    ..WITH_TEXT_OUTPUT_DESCRIPTOR
};
pub const TEST_RUNNER_UNSUPPORTED_PLUGIN_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TESTING.UNSUPPORTED_RUNNER_PLUGIN",
    identifier: Some("RunMat:Testing:UnsupportedRunnerPlugin"),
    when: "The installed runner cannot execute the plugin's lifecycle.",
    message: "this TestRunner supports XML, diagnostic recording, and folder coverage plugins",
};
pub const TEST_RUNNER_PLUGIN_OUTPUT_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TESTING.ADD_PLUGIN_OUTPUTS",
    identifier: Some("RunMat:Testing:AddPluginOutputs"),
    when: "An explicit output is requested from addPlugin.",
    message: "TestRunner.addPlugin does not return an output",
};
pub const ADD_PLUGIN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "runner.addPlugin(plugin)",
            inputs: RUNNER_AND_PLUGIN,
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "addPlugin(runner, plugin)",
            inputs: RUNNER_AND_PLUGIN,
            outputs: &[],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[
        TEST_RUNNER_PLUGIN_OUTPUT_ERROR,
        TEST_RUNNER_UNSUPPORTED_PLUGIN_ERROR,
        BuiltinErrorDescriptor {
            code: "RM.TESTING.RUNNER_PLUGIN",
            identifier: Some("RunMat:Testing:InvalidRunner"),
            when: "The receiver is not a TestRunner handle, or the plugin list cannot be updated.",
            message: "addPlugin requires a TestRunner handle and TestRunnerPlugin",
        },
    ],
};
pub const TEST_RUNNER_RUN_OUTPUT_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TESTING.RUN_RESULT_OUTPUTS",
    identifier: Some("RunMat:Testing:TooManyRunOutputs"),
    when: "More than one output is requested from TestRunner.run.",
    message: "TestRunner.run returns at most one result array",
};
pub const TEST_RUNNER_RUN_UNQUALIFIED_SIGNATURE: BuiltinSignatureDescriptor =
    BuiltinSignatureDescriptor {
        label: "results = run(runner, suite)",
        inputs: RUNNER_AND_SUITE,
        outputs: RESULT_OUTPUT,
    };
pub const TEST_RUNNER_RUN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "results = runner.run(suite)",
        inputs: RUNNER_AND_SUITE,
        outputs: RESULT_OUTPUT,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[
        TEST_RUNNER_RUN_OUTPUT_ERROR,
        BuiltinErrorDescriptor {
            code: "RM.TESTING.RUNNER_RUN",
            identifier: Some("RunMat:Testing:InvalidRunner"),
            when: "The receiver is not a TestRunner handle.",
            message: "TestRunner.run requires a TestRunner handle",
        },
        BuiltinErrorDescriptor {
            code: "RM.TESTING.EXECUTOR_REQUIRED",
            identifier: Some("RunMat:Testing:RequiresExecutor"),
            when: "No Core test executor is installed for this runtime session.",
            message: "test execution requires an active Core test executor",
        },
    ],
};
pub const TEST_SUITE_RUN_UNQUALIFIED_SIGNATURE: BuiltinSignatureDescriptor =
    BuiltinSignatureDescriptor {
        label: "results = run(suite)",
        inputs: &[SUITE_INPUT],
        outputs: RESULT_OUTPUT,
    };
pub const TEST_SUITE_RUN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "results = suite.run()",
        inputs: &[SUITE_INPUT],
        outputs: RESULT_OUTPUT,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[TEST_SUITE_RUN_OUTPUT_ERROR],
};
pub const TEST_SUITE_RUN_OUTPUT_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TESTING.SUITE_RESULT_OUTPUTS",
    identifier: Some("RunMat:Testing:TooManyRunOutputs"),
    when: "More than one output is requested from TestSuite.run.",
    message: "TestSuite.run returns at most one result array",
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
    name: &'static str,
    docs: BuiltinDocumentation,
    descriptor: &'static BuiltinDescriptor,
    infer: fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
    async_behavior: BuiltinAsyncBehavior,
    purity: BuiltinPurity,
    effects: &'static [EffectKind],
    capabilities: &'static [CapabilityRequirement],
}

const fn entry(definition: EntryDefinition) -> BuiltinCatalogEntry {
    let EntryDefinition {
        name,
        docs,
        descriptor,
        infer,
        async_behavior,
        purity,
        effects,
        capabilities,
    } = definition;
    BuiltinCatalogEntry {
        audience: crate::BuiltinCatalogAudience::Public,
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        identity: BuiltinCatalogIdentity { name },
        category: "testing",
        documentation: docs,
        descriptor,
        contract: BuiltinContractDeclaration {
            maturity: BuiltinContractMaturity::Incomplete,
            inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
            compatibility: BuiltinCompatibility::Matlab,
            async_behavior,
            purity,
            semantic_kind: BuiltinSemanticKind::General,
            workspace_effect: None,
            environment_effect: None,
            effects,
            capabilities,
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

pub const FUNCTIONTESTS_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    name: "functiontests",
    docs: documentation::FUNCTIONTESTS,
    descriptor: &FUNCTIONTESTS_DESCRIPTOR,
    infer: inference::functiontests,
    async_behavior: BuiltinAsyncBehavior::NeverSuspends,
    // Labels come from the invocation's already-bound source record. This
    // reads neither session environment variables nor host/filesystem state.
    purity: BuiltinPurity::DeterministicReadOnly,
    effects: &[EffectKind::MayThrow],
    capabilities: &[],
});
pub const WITH_TEXT_OUTPUT_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    name: "matlab.unittest.TestRunner.withTextOutput",
    docs: documentation::WITH_TEXT_OUTPUT,
    descriptor: &WITH_TEXT_OUTPUT_DESCRIPTOR,
    infer: inference::with_text_output,
    async_behavior: BuiltinAsyncBehavior::MaySuspend,
    purity: BuiltinPurity::DeterministicReadOnly,
    effects: &[
        EffectKind::EnvironmentRead,
        EffectKind::MaySuspend,
        EffectKind::MayThrow,
    ],
    capabilities: &[],
});
pub const WITH_NO_PLUGINS_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    name: "matlab.unittest.TestRunner.withNoPlugins",
    docs: documentation::WITH_NO_PLUGINS,
    descriptor: &WITH_NO_PLUGINS_DESCRIPTOR,
    infer: inference::with_no_plugins,
    async_behavior: BuiltinAsyncBehavior::MaySuspend,
    purity: BuiltinPurity::DeterministicReadOnly,
    effects: &[
        EffectKind::EnvironmentRead,
        EffectKind::MaySuspend,
        EffectKind::MayThrow,
    ],
    capabilities: &[],
});
pub const WITH_DEFAULT_PLUGINS_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    name: "matlab.unittest.TestRunner.withDefaultPlugins",
    docs: documentation::WITH_DEFAULT_PLUGINS,
    descriptor: &WITH_DEFAULT_PLUGINS_DESCRIPTOR,
    infer: inference::with_text_output,
    async_behavior: BuiltinAsyncBehavior::MaySuspend,
    purity: BuiltinPurity::DeterministicReadOnly,
    effects: &[
        EffectKind::EnvironmentRead,
        EffectKind::MaySuspend,
        EffectKind::MayThrow,
    ],
    capabilities: &[],
});
pub const TESTRUNNER_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    name: "testrunner",
    docs: documentation::TESTRUNNER,
    descriptor: &TESTRUNNER_DESCRIPTOR,
    infer: inference::testrunner,
    async_behavior: BuiltinAsyncBehavior::MaySuspend,
    purity: BuiltinPurity::DeterministicReadOnly,
    effects: &[
        EffectKind::EnvironmentRead,
        EffectKind::MaySuspend,
        EffectKind::MayThrow,
    ],
    capabilities: &[],
});
pub const ADD_PLUGIN_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    name: "matlab.unittest.TestRunner.addPlugin",
    docs: documentation::ADD_PLUGIN,
    descriptor: &ADD_PLUGIN_DESCRIPTOR,
    infer: inference::add_plugin,
    async_behavior: BuiltinAsyncBehavior::NeverSuspends,
    purity: BuiltinPurity::Impure,
    effects: &[EffectKind::EnvironmentWrite, EffectKind::MayThrow],
    capabilities: &[],
});
const TEST_RUN_EFFECTS: &[EffectKind] = &[
    EffectKind::EnvironmentRead,
    EffectKind::FilesystemRead,
    EffectKind::FilesystemWrite,
    EffectKind::UserInterface,
    EffectKind::Clock,
    EffectKind::HostCallback,
    EffectKind::MaySuspend,
    EffectKind::MayThrow,
    EffectKind::Unknown,
];
pub const TEST_RUNNER_RUN_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    name: "matlab.unittest.TestRunner.run",
    docs: documentation::RUN,
    descriptor: &TEST_RUNNER_RUN_DESCRIPTOR,
    infer: inference::run,
    async_behavior: BuiltinAsyncBehavior::MaySuspend,
    purity: BuiltinPurity::Impure,
    effects: TEST_RUN_EFFECTS,
    capabilities: &[CapabilityRequirement::Filesystem],
});
pub const TEST_SUITE_RUN_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    name: "matlab.unittest.TestSuite.run",
    docs: documentation::SUITE_RUN,
    descriptor: &TEST_SUITE_RUN_DESCRIPTOR,
    infer: inference::suite_run,
    async_behavior: BuiltinAsyncBehavior::MaySuspend,
    purity: BuiltinPurity::Impure,
    effects: TEST_RUN_EFFECTS,
    capabilities: &[CapabilityRequirement::Filesystem],
});

pub const STAGED_TEST_PLUGIN_STORE: &str = "__runmat_test_plugin_store_in__";
pub const STAGED_TEST_PLUGIN_RETRIEVE: &str = "__runmat_test_plugin_retrieve_from__";
const BUFFER_PLUGIN: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "plugin",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The original selected authored plugin instance.",
};
const BUFFER: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "buffer",
    description: "The original selected group communication buffer.",
    ..BUFFER_PLUGIN
};
const BUFFER_VALUE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "value",
    description: "One value stored in the selected group buffer.",
    ..BUFFER_PLUGIN
};
const BUFFER_KEY: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "DefaultData",
    description: "Fallback option for an unwritten selected group buffer.",
    ..BUFFER_PLUGIN
};
const BUFFER_STORE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "plugin.storeIn(buffer,value)",
        inputs: &[BUFFER_PLUGIN, BUFFER, BUFFER_VALUE],
        outputs: &[],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::HiddenInternal,
    errors: &[],
};
const BUFFER_RETRIEVE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "value = plugin.retrieveFrom(buffer)",
            inputs: &[BUFFER_PLUGIN, BUFFER],
            outputs: &[BUFFER_VALUE],
        },
        BuiltinSignatureDescriptor {
            label: "value = plugin.retrieveFrom(buffer,DefaultData=value)",
            inputs: &[BUFFER_PLUGIN, BUFFER, BUFFER_KEY, BUFFER_VALUE],
            outputs: &[BUFFER_VALUE],
        },
    ],
    ..BUFFER_STORE_DESCRIPTOR
};
const BUFFER_STORE: BuiltinCatalogEntry = entry(EntryDefinition {
    name: STAGED_TEST_PLUGIN_STORE,
    docs: BuiltinDocumentation::EMPTY,
    descriptor: &BUFFER_STORE_DESCRIPTOR,
    infer: inference::buffer_store,
    async_behavior: BuiltinAsyncBehavior::NeverSuspends,
    purity: BuiltinPurity::Impure,
    effects: &[EffectKind::EnvironmentWrite, EffectKind::MayThrow],
    capabilities: &[],
});
const BUFFER_RETRIEVE: BuiltinCatalogEntry = entry(EntryDefinition {
    name: STAGED_TEST_PLUGIN_RETRIEVE,
    docs: BuiltinDocumentation::EMPTY,
    descriptor: &BUFFER_RETRIEVE_DESCRIPTOR,
    infer: inference::buffer_retrieve,
    async_behavior: BuiltinAsyncBehavior::NeverSuspends,
    purity: BuiltinPurity::DeterministicReadOnly,
    effects: &[EffectKind::EnvironmentRead, EffectKind::MayThrow],
    capabilities: &[],
});

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &FUNCTIONTESTS_CATALOG_ENTRY,
    &WITH_TEXT_OUTPUT_CATALOG_ENTRY,
    &WITH_NO_PLUGINS_CATALOG_ENTRY,
    &WITH_DEFAULT_PLUGINS_CATALOG_ENTRY,
    &TESTRUNNER_CATALOG_ENTRY,
    &ADD_PLUGIN_CATALOG_ENTRY,
    &TEST_RUNNER_RUN_CATALOG_ENTRY,
    &TEST_SUITE_RUN_CATALOG_ENTRY,
    &BUFFER_STORE,
    &BUFFER_RETRIEVE,
];
