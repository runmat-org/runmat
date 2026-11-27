//! Physical GPU inventory is not provider-name presence or active selection.
use super::*;
use crate::catalog::inference::{
    argument_error, default_double_scalar, finish_fixed, finish_fixed_outputs,
};
use runmat_types::{
    CallInference, CallRequest, DynamicReason, NumericClass, NumericDomain, NumericFact, ShapeFact,
    StorageFact, ValueFact, ValueKindFact,
};

pub(super) fn infer_count(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = if request.arguments.len() > 1 {
        vec![argument_error(
            "RM.GPU_INVENTORY.ARITY",
            "gpuDeviceCount accepts at most one count mode",
            1,
        )]
    } else {
        vec![]
    };
    let indices = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![Some(1), None]),
        StorageFact::Dense,
    );
    finish_fixed_outputs(
        entry,
        request,
        vec![default_double_scalar(), indices],
        diagnostics,
    )
}
fn infer_table(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = if request.arguments.len() > 1 {
        vec![argument_error(
            "RM.GPU_INVENTORY.ARITY",
            "gpuDeviceTable accepts at most one property list",
            1,
        )]
    } else {
        vec![]
    };
    finish_fixed(
        entry,
        request,
        ValueFact::unknown(DynamicReason::RuntimeValue),
        diagnostics,
    )
}
const COUNT_INPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "countMode",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Optional,
    default: Some("'all'"),
    description: "all, supported or available.",
}];
const COUNT_OUTPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "n",
        ty: BuiltinParamType::NumericScalar,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Number of devices in the selected count mode.",
    },
    BuiltinParamDescriptor {
        name: "indx",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Optional,
        default: None,
        description:
            "One-based row vector of the same device indices used by gpuDevice and gpuDeviceTable.",
    },
];
const TABLE_INPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor { name: "props", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Optional, default: None, description: "Ordered string-array or cellstr property names; omission selects the five standard inventory properties." }];
const TABLE_OUTPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "tbl",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description:
        "One table row per detected physical GPU, including unsupported/unavailable devices.",
}];
const COUNT_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "[n,indx] = gpuDeviceCount(countMode)",
    inputs: COUNT_INPUTS,
    outputs: COUNT_OUTPUTS,
}];
const TABLE_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "tbl = gpuDeviceTable(props)",
    inputs: TABLE_INPUTS,
    outputs: TABLE_OUTPUTS,
}];
const COUNT_ERRORS: &[BuiltinErrorDescriptor] = &[BuiltinErrorDescriptor { code: "RM.GPU_INVENTORY.COUNT", identifier: Some("RunMat:gpuDeviceCount:Inventory"), when: "A count mode/output request is invalid, the physical driver cannot be queried, or the host cannot admit this inventory operation.", message: "GPU device count inventory request is unavailable or invalid" }];
const TABLE_ERRORS: &[BuiltinErrorDescriptor] = &[BuiltinErrorDescriptor { code: "RM.GPU_INVENTORY.TABLE", identifier: Some("RunMat:gpuDeviceTable:Inventory"), when: "A property is unknown/duplicated/unreported, or physical inventory/table materialization is unavailable in the host.", message: "GPU device property inventory request is unavailable or invalid" }];
const COUNT_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: COUNT_SIGNATURES,
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: COUNT_ERRORS,
};
const TABLE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: TABLE_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: TABLE_ERRORS,
};

const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection { heading: "Count and inspect devices", paragraphs: &[
        "Use `n = gpuDeviceCount()` or `[n,indx] = gpuDeviceCount('all')` to count driver-detected devices, including rows that the current computation backend cannot use. Use 'supported' for devices whose backend initialization succeeds and 'available' for supported owners authorized and available in the invoking session. The indices are a 1-by-n double row vector; zero devices return a 1-by-0 index vector. Detection, support, availability and selection are separate facts.",
        "`gpuDeviceTable()` returns Index, Name, ComputeCapability, DeviceAvailable and DeviceSelected columns in that order. It includes every detected row. Pass an ordered string array or cell array of character vectors to select reported properties. Any property that gpuDevice returns can be selected; an empty list gives a table with one row per device and no variables. Row-vector properties (MaxThreadBlockSize, MaxGridSize) become n-by-3 variables and LastAccessed a datetime variable.",
        "Indices belong to one retained physical driver catalog and are shared by count, table and gpuDevice(index). Enumeration/probing retains owners without registering them for ambient selection or resetting devices. Default initialization or successful gpuDevice selection registers a computation owner. The existing gpuArray/canUseGPU selection remains the computation authority. A selected device fenced by reset is not reported available.",
    ] },
    BuiltinDocumentationSection { heading: "Driver metadata and current limits", paragraphs: &[
        "Native WGPU uses the configured backend and retains the actual enumerated adapter objects. It excludes adapters the driver identifies as CPU devices. If that catalog contains no GPU, a CUDA-enabled build can report CUDA driver devices as detected but unsupported by the general GPUDevice computation contract. Driver catalogs are not merged by name/vendor: identical names do not establish physical identity. Device hot-plug refresh and cross-driver hardware identity reconciliation remain unfinished.",
        "ComputeCapability is an NVIDIA CUDA major.minor query. CUDA driver rows preserve a successful query. A WGPU graphics feature level is never converted into a CUDA capability. Non-CUDA devices and rows without an identity-bound CUDA query contain missing string elements in this column, rather than zero or fabricated version text.",
        "Inside a scheduled worker, 'available' counts the physical devices already assigned to that worker and usable in its session. It does not probe additional devices. A CPU-only worker has no available GPU. If an assigned device has no retained physical index, the query reports an error.",
        "A browser cannot enumerate physical adapters. There the catalog lists only the WebGPU adapters RunMat registered for computation, in the order gpuDevice(index) uses; with none registered, every count mode returns 0 and a 1-by-0 index vector.",
        "The CPU-only worker result also works in a finite workspace. Enumerating native driver inventory still requires an unbounded workspace. Worker 'supported' counts and worker tables remain unavailable. An unmeasured device property is NaN; a missing driver source reports an error.",
    ] },
];
const EVIDENCE: BuiltinDocumentationEvidence = BuiltinDocumentationEvidence {
    implementation: &[BuiltinDocumentationLink { label: "Physical driver inventory", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-accelerate-api/src/device_inventory.rs") }],
    verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Physical detection and support separation", location: "crates/runmat-accelerate-api/src/device_inventory.rs tests" }], notes: &["Source checkpoint; native driver and host qualification pending."],
};
const EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "physical-inventory",
    title: "Compare the physical GPU indices",
    program: "[n,idx] = gpuDeviceCount('all');\ndevices = gpuDeviceTable();",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Native,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(n == height(devices)); assert(isequal(idx,devices.Index'));",
    },
}];
macro_rules! documentation { ($name:literal, $summary:literal) => { BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog, title: Some($name), slug: Some($name), summary: $summary, description: $summary,
    keywords: &["gpu", "devices", "inventory", "driver", "availability"], related: &["gpuDevice", "gpuDeviceCount", "gpuDeviceTable", "canUseGPU"],
    sections: SECTIONS, examples: EXAMPLES, example_exemption: None, faqs: &[],
    links: &[
        BuiltinDocumentationLink { label: "R2026a gpuDeviceCount", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/parallel-computing/parallel.gpu.gpudevice.gpudevicecount.html") },
        BuiltinDocumentationLink { label: "R2026a gpuDeviceTable", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/parallel-computing/parallel.gpu.gpudevice.gpudevicetable.html") },
    ], media: &[], evidence: EVIDENCE, introduced: Some("0.7.3"), status: Some(BuiltinDocumentationStatus::Partial),
} }; }
macro_rules! entry {
    ($constant:ident, $name:literal, $summary:literal, $descriptor:ident, $inference:ident) => {
        pub(super) const $constant: BuiltinCatalogEntry = BuiltinCatalogEntry {
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            identity: BuiltinCatalogIdentity { name: $name },
            documentation: documentation!($name, $summary),
            descriptor: &$descriptor,
            contract: BuiltinContractDeclaration {
                maturity: BuiltinContractMaturity::Incomplete,
                inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
                    $inference,
                )),
                compatibility: BuiltinCompatibility::Matlab,
                async_behavior: BuiltinAsyncBehavior::MaySuspend,
                purity: BuiltinPurity::Impure,
                semantic_kind: BuiltinSemanticKind::General,
                workspace_effect: None,
                environment_effect: None,
                effects: &[
                    EffectKind::EnvironmentRead,
                    EffectKind::EnvironmentWrite,
                    EffectKind::MaySuspend,
                    EffectKind::MayThrow,
                ],
                capabilities: &[],
            },
            extensions: &[],
            integer_capabilities: &[],
            ..GPU_DEVICE_CATALOG_ENTRY
        };
    };
}
entry!(
    COUNT,
    "gpuDeviceCount",
    "Count driver-detected, supported or available GPU devices.",
    COUNT_DESCRIPTOR,
    infer_count
);
entry!(
    TABLE,
    "gpuDeviceTable",
    "Inspect driver GPU properties without changing device selection.",
    TABLE_DESCRIPTOR,
    infer_table
);
