use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, CapabilityRequirement, EffectKind, ExecutionStackRequirement,
    ObjectFact, ShapeFact, StaticClassIdentity, StorageFact, ValueFact, ValueKindFact,
};

const PLAN: StaticClassIdentity = StaticClassIdentity::new("matlab.buildtool.Plan");

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "plan = buildplan(fcns)",
        inputs: &[BuiltinParamDescriptor {
            name: "fcns",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Cell vector of local function handles from the selected BuildFile.",
        }],
        outputs: &[BuiltinParamDescriptor {
            name: "plan",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Typed matlab.buildtool.Plan value.",
        }],
    }],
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
            code: "RM.BUILDPLAN.EMPTY_PLAN_UNAVAILABLE",
            identifier: Some("RunMat:buildplan:EmptyPlanUnavailable"),
            when: "No input was supplied.",
            message: "Building an empty editable Plan is not supported.",
        },
    ],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 1
        || !matches!(
            request.arguments.first().map(|input| &input.kind),
            Some(ValueKindFact::Cell(_) | ValueKindFact::Unknown)
        )
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-BUILDPLAN-INPUT",
            "buildplan expects one cell vector of local BuildFile function handles",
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
        summary: "Create a plan from local task functions in a selected BuildFile.",
        description: "In a BuildFile selected by the native interpreter host, `buildplan(localfunctions)` returns a Plan containing the file's local functions whose names end in `Task`. The suffix is case-insensitive. Each task keeps the function's original action and uses its first help line as its description.",
        keywords: &["build plan", "BuildFile", "localfunctions"], related: &["localfunctions"],
        sections: &[BuiltinDocumentationSection { heading: "Availability", paragraphs: &[
            "The host must select and evaluate the BuildFile. The constructor accepts a cell vector of handles from that file, and the BuildFile can set `Plan.DefaultTasks` before returning its Plan.",
            "Standalone use, the no-input constructor, adding or editing tasks by name, and the `buildtool` command are unavailable.",
        ] }],
        example_exemption: Some("Standalone examples have no BuildFile selection; this constructor requires the native BuildFile host."),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete, inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab, async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        purity: BuiltinPurity::Impure, semantic_kind: BuiltinSemanticKind::General, workspace_effect: None, environment_effect: None,
        effects: &[EffectKind::HostCallback, EffectKind::MayThrow], capabilities: &[CapabilityRequirement::HostRuntime],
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

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&BUILDPLAN_CATALOG_ENTRY];
