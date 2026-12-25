//! Test fixture construction and lifecycle methods.

use crate::*;
use runmat_types::{
    CallInference, CallRequest, CapabilityRequirement, EffectKind, ExecutionStackRequirement,
};

mod documentation;
mod inference;
#[cfg(test)]
mod tests;

const PATH_INPUT: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "folders",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Existing folders as a character vector, string array or cell array of character vectors.",
    },
    BuiltinParamDescriptor::option_name("name1", "Optional IncludingSubfolders and Position controls."),
    BuiltinParamDescriptor::option_value("value1"),
    BuiltinParamDescriptor::option_name("name2", "Optional IncludingSubfolders and Position controls."),
    BuiltinParamDescriptor::option_value("value2"),
];
const NO_INPUTS: &[BuiltinParamDescriptor] = &[];
const TEST_CASE_RECEIVER: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "testCase",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "TestCase or subclass in an active test lifecycle.",
};
const RECEIVER_AND_FIXTURE: &[BuiltinParamDescriptor] = &[
    TEST_CASE_RECEIVER,
    BuiltinParamDescriptor {
        name: "fixture",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Handle fixture object.",
    },
];
const SHARED_INPUTS: &[BuiltinParamDescriptor] = &[
    TEST_CASE_RECEIVER,
    BuiltinParamDescriptor {
        name: "fixtureClassName",
        ty: BuiltinParamType::StringScalar,
        arity: BuiltinParamArity::Optional,
        default: None,
        description: "Fully qualified concrete fixture class to select.",
    },
];
const TEARDOWN_INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "testCase",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "TestCase or subclass in an active test lifecycle.",
    },
    BuiltinParamDescriptor {
        name: "teardownFcn",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Function handle invoked at teardown.",
    },
    BuiltinParamDescriptor {
        name: "input",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Arguments retained for the teardown callback.",
    },
];
const OBJECT_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "fixture",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Concrete handle fixture object.",
}];
const EMPTY_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "result",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Empty double matrix; teardown registration is an effect.",
}];

const PATH_SIGNATURES: &[BuiltinSignatureDescriptor] = &[
    BuiltinSignatureDescriptor {
        label: "fixture = matlab.unittest.fixtures.PathFixture(folders)",
        inputs: PATH_INPUT.split_at(1).0,
        outputs: OBJECT_OUTPUT,
    },
    BuiltinSignatureDescriptor {
        label: "fixture = matlab.unittest.fixtures.PathFixture(folders, Name, Value)",
        inputs: PATH_INPUT.split_at(3).0,
        outputs: OBJECT_OUTPUT,
    },
    BuiltinSignatureDescriptor {
        label:
            "fixture = matlab.unittest.fixtures.PathFixture(folders, Name1, Value1, Name2, Value2)",
        inputs: PATH_INPUT.split_at(5).0,
        outputs: OBJECT_OUTPUT,
    },
];
const TEMP_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "fixture = matlab.unittest.fixtures.TemporaryFolderFixture()",
    inputs: NO_INPUTS,
    outputs: OBJECT_OUTPUT,
}];
const WARNING_INPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "warnings",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Warning identifiers to suppress.",
}];
const WARNING_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "fixture = matlab.unittest.fixtures.SuppressedWarningsFixture(warnings)",
    inputs: WARNING_INPUT,
    outputs: OBJECT_OUTPUT,
}];
const CURRENT_INPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "folder",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Folder to use while the fixture is active.",
}];
const CURRENT_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "fixture = matlab.unittest.fixtures.CurrentFolderFixture(folder)",
    inputs: CURRENT_INPUT,
    outputs: OBJECT_OUTPUT,
}];
const WORKING_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "fixture = matlab.unittest.fixtures.WorkingFolderFixture()",
    inputs: NO_INPUTS,
    outputs: OBJECT_OUTPUT,
}];
const APPLY_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "fixture = applyFixture(testCase, fixture)",
    inputs: RECEIVER_AND_FIXTURE,
    outputs: OBJECT_OUTPUT,
}];
const SHARED_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "fixtures = getSharedTestFixtures(testCase, fixtureClassName)",
    inputs: SHARED_INPUTS,
    outputs: OBJECT_OUTPUT,
}];
const TEARDOWN_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "addTeardown(testCase, teardownFcn, input, ...)",
    inputs: TEARDOWN_INPUTS,
    outputs: EMPTY_OUTPUT,
}];
const FIXTURE_ERRORS: &[BuiltinErrorDescriptor] = &[BuiltinErrorDescriptor {
    code: "RM.TESTING.INVALID_FIXTURE",
    identifier: Some("RunMat:Testing:InvalidFixture"),
    when: "The fixture form, receiver, handle or lifecycle is invalid, or setup fails.",
    message: "A supported fixture and an active test lifecycle are required",
}];
const TEARDOWN_ERRORS: &[BuiltinErrorDescriptor] = &[BuiltinErrorDescriptor {
    code: "RM.TESTING.ADD_TEARDOWN",
    identifier: Some("RunMat:Testing:AddTeardown"),
    when: "The callback or active lifecycle is invalid, or the command limit is reached.",
    message: "A function handle and an active test lifecycle are required",
}];

pub const PATH_FIXTURE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: PATH_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: FIXTURE_ERRORS,
};
pub const TEMPORARY_FOLDER_FIXTURE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: TEMP_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: FIXTURE_ERRORS,
};
pub const SUPPRESSED_WARNINGS_FIXTURE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: WARNING_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: FIXTURE_ERRORS,
};
pub const CURRENT_FOLDER_FIXTURE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: CURRENT_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: FIXTURE_ERRORS,
};
pub const WORKING_FOLDER_FIXTURE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: WORKING_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: FIXTURE_ERRORS,
};
pub const APPLY_FIXTURE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: APPLY_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: FIXTURE_ERRORS,
};
pub const SHARED_FIXTURES_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: SHARED_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: FIXTURE_ERRORS,
};
pub const ADD_TEARDOWN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: TEARDOWN_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: TEARDOWN_ERRORS,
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
    effects: &'static [EffectKind],
    capabilities: &'static [CapabilityRequirement],
    async_behavior: BuiltinAsyncBehavior,
    environment_effect: Option<BuiltinEnvironmentEffect>,
    purity: BuiltinPurity,
}

const fn entry(definition: EntryDefinition) -> BuiltinCatalogEntry {
    let EntryDefinition {
        name,
        docs,
        descriptor,
        infer,
        effects,
        capabilities,
        async_behavior,
        environment_effect,
        purity,
    } = definition;
    BuiltinCatalogEntry {
        audience: crate::BuiltinCatalogAudience::Public,
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        identity: BuiltinCatalogIdentity { name },
        category: "testing/fixtures",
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
            environment_effect,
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

pub const PATH_FIXTURE_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    name: "matlab.unittest.fixtures.PathFixture",
    docs: documentation::PATH_FIXTURE,
    descriptor: &PATH_FIXTURE_DESCRIPTOR,
    infer: inference::path_fixture,
    effects: &[
        EffectKind::EnvironmentRead,
        EffectKind::FilesystemRead,
        EffectKind::MaySuspend,
        EffectKind::MayThrow,
    ],
    capabilities: &[CapabilityRequirement::Filesystem],
    async_behavior: BuiltinAsyncBehavior::MaySuspend,
    environment_effect: None,
    purity: BuiltinPurity::DeterministicReadOnly,
});
pub const TEMPORARY_FOLDER_FIXTURE_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    name: "matlab.unittest.fixtures.TemporaryFolderFixture",
    docs: documentation::TEMPORARY_FOLDER_FIXTURE,
    descriptor: &TEMPORARY_FOLDER_FIXTURE_DESCRIPTOR,
    infer: inference::temporary_folder_fixture,
    effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
    capabilities: &[],
    async_behavior: BuiltinAsyncBehavior::MaySuspend,
    environment_effect: None,
    purity: BuiltinPurity::Pure,
});
pub const SUPPRESSED_WARNINGS_FIXTURE_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    name: "matlab.unittest.fixtures.SuppressedWarningsFixture",
    docs: documentation::SUPPRESSED_WARNINGS_FIXTURE,
    descriptor: &SUPPRESSED_WARNINGS_FIXTURE_DESCRIPTOR,
    infer: inference::suppressed_warnings_fixture,
    effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
    capabilities: &[],
    async_behavior: BuiltinAsyncBehavior::MaySuspend,
    environment_effect: None,
    purity: BuiltinPurity::Pure,
});
pub const CURRENT_FOLDER_FIXTURE_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    name: "matlab.unittest.fixtures.CurrentFolderFixture",
    docs: documentation::CURRENT_FOLDER_FIXTURE,
    descriptor: &CURRENT_FOLDER_FIXTURE_DESCRIPTOR,
    infer: inference::current_folder_fixture,
    effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
    capabilities: &[],
    async_behavior: BuiltinAsyncBehavior::MaySuspend,
    environment_effect: None,
    purity: BuiltinPurity::Pure,
});
pub const WORKING_FOLDER_FIXTURE_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    name: "matlab.unittest.fixtures.WorkingFolderFixture",
    docs: documentation::WORKING_FOLDER_FIXTURE,
    descriptor: &WORKING_FOLDER_FIXTURE_DESCRIPTOR,
    infer: inference::working_folder_fixture,
    effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
    capabilities: &[],
    async_behavior: BuiltinAsyncBehavior::MaySuspend,
    environment_effect: None,
    purity: BuiltinPurity::Pure,
});
pub const APPLY_FIXTURE_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    name: "matlab.unittest.TestCase.applyFixture",
    docs: documentation::APPLY_FIXTURE,
    descriptor: &APPLY_FIXTURE_DESCRIPTOR,
    infer: inference::apply_fixture,
    effects: &[
        EffectKind::EnvironmentRead,
        EffectKind::EnvironmentWrite,
        EffectKind::FilesystemRead,
        EffectKind::FilesystemWrite,
        EffectKind::MaySuspend,
        EffectKind::MayThrow,
    ],
    capabilities: &[CapabilityRequirement::Filesystem],
    async_behavior: BuiltinAsyncBehavior::MaySuspend,
    environment_effect: Some(BuiltinEnvironmentEffect::PathMutation),
    purity: BuiltinPurity::Impure,
});
pub const ADD_TEARDOWN_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    name: "matlab.unittest.TestCase.addTeardown",
    docs: documentation::ADD_TEARDOWN,
    descriptor: &ADD_TEARDOWN_DESCRIPTOR,
    infer: inference::add_teardown,
    effects: &[
        EffectKind::HostCallback,
        EffectKind::MayThrow,
        EffectKind::Unknown,
    ],
    capabilities: &[],
    async_behavior: BuiltinAsyncBehavior::NeverSuspends,
    environment_effect: None,
    purity: BuiltinPurity::Impure,
});

pub const SHARED_FIXTURES_CATALOG_ENTRY: BuiltinCatalogEntry = entry(EntryDefinition {
    name: "matlab.unittest.TestCase.getSharedTestFixtures",
    docs: documentation::SHARED_FIXTURES,
    descriptor: &SHARED_FIXTURES_DESCRIPTOR,
    infer: inference::get_shared_test_fixtures,
    effects: &[EffectKind::EnvironmentRead, EffectKind::MayThrow],
    capabilities: &[],
    async_behavior: BuiltinAsyncBehavior::NeverSuspends,
    environment_effect: None,
    purity: BuiltinPurity::DeterministicReadOnly,
});

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &PATH_FIXTURE_CATALOG_ENTRY,
    &TEMPORARY_FOLDER_FIXTURE_CATALOG_ENTRY,
    &SUPPRESSED_WARNINGS_FIXTURE_CATALOG_ENTRY,
    &CURRENT_FOLDER_FIXTURE_CATALOG_ENTRY,
    &WORKING_FOLDER_FIXTURE_CATALOG_ENTRY,
    &APPLY_FIXTURE_CATALOG_ENTRY,
    &ADD_TEARDOWN_CATALOG_ENTRY,
    &SHARED_FIXTURES_CATALOG_ENTRY,
];
