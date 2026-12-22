use crate::*;
pub const RECTANGLE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "rectangle" },
    category: "plotting",
    documentation: DOCUMENTATION,
    descriptor: &RECTANGLE_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            runmat_types::EffectKind::EnvironmentRead,
            runmat_types::EffectKind::UserInterface,
            runmat_types::EffectKind::HostCallback,
            runmat_types::EffectKind::MayThrow,
        ],
        capabilities: &[runmat_types::CapabilityRequirement::UserInterface],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::Host,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::Unsupported,
    },
    link: BuiltinLinkContract {
        reachability: BuiltinReachability::Always,
        policy: BuiltinLinkPolicy::PortableRuntime,
        execution_stack: runmat_types::ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
};
pub const RECTANGLE_ERROR_INVALID_ARGUMENT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.RECTANGLE.INVALID_ARGUMENT",
    identifier: Some("RunMat:rectangle:InvalidArgument"),
    when: "Axes handle or property values are invalid.",
    message: "rectangle: invalid argument",
};

pub const RECTANGLE_ERROR_INTERNAL: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.RECTANGLE.INTERNAL",
    identifier: Some("RunMat:rectangle:Internal"),
    when: "Internal plotting state update fails.",
    message: "rectangle: internal operation failed",
};

const RECTANGLE_ERRORS: [BuiltinErrorDescriptor; 3] = [
    RECTANGLE_ERROR_INVALID_ARGUMENT,
    RECTANGLE_ERROR_INTERNAL,
    RECTANGLE_ERROR_TOO_MANY_OUTPUTS,
];
pub const RECTANGLE_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.RECTANGLE.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:rectangle:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "rectangle: too many output arguments",
};

pub const RECTANGLE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &RECTANGLE_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &RECTANGLE_ERRORS,
};

const RECTANGLE_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "h = rectangle(Name, Value, ...)",
    inputs: &[BuiltinParamDescriptor {
        name: "args",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Optional axes handle followed by property and value pairs.",
    }],
    outputs: &[BuiltinParamDescriptor {
        name: "h",
        ty: BuiltinParamType::NumericScalar,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Rectangle graphics handle.",
    }],
}];
fn infer(
    request: &runmat_types::CallRequest,
    entry: &BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    use crate::catalog::inference::{argument_error, finish_fixed_outputs, possible_axes_target};
    use runmat_types::*;
    let mut diagnostics = Vec::new();
    let n = request.arguments.len();
    if n % 2 == 1 && !possible_axes_target(&request.arguments[0]) {
        diagnostics.push(argument_error(
            "RM-CATALOG-RECTANGLE-PAIRS",
            "rectangle expects an optional axes handle and property pairs",
            n,
        ));
    }
    let mut handle = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![Some(1), Some(1)]),
        StorageFact::Dense,
    );
    handle.residency = ResidencyFact::Host;
    finish_fixed_outputs(entry, request, vec![handle], diagnostics)
}
const DOCUMENTATION:BuiltinDocumentation=BuiltinDocumentation{
authority:BuiltinDocumentationAuthority::Catalog,title:Some("rectangle"),slug:Some("rectangle"),
summary:"Add a rectangle or ellipse to an axes.",
description:"Use Position to set the lower-left corner, width and height in data units. An optional leading axes handle selects the target. The rectangle preserves plots already on those axes.",
keywords:&["rectangle","ellipse","curvature"],related:&["patch","line","get","set"],
sections:&[BuiltinDocumentationSection{heading:"Shape and appearance",paragraphs:&["Set Curvature to [1 1] for an ellipse. A scalar sets both corner diameters relative to the shorter side. Values range from zero to one.","Use FaceColor and EdgeColor to choose colors or hide the fill or edge with 'none'. Use LineWidth to set the edge width."]}],
examples:&[BuiltinExample{id:"rounded",title:"Draw a rounded rectangle",program:"r = rectangle('Position',[1 2 3 4],'Curvature',0.25);",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::BrowserGraphics,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Figure{minimum_figures:1,assertions:"assert(isequal(get(r,'Position'),[1 2 3 4]));"}}],
example_exemption:None,faqs:&[],links:&[],media:&[],
evidence:BuiltinDocumentationEvidence{implementation:&[BuiltinDocumentationLink{label:"Geometry",target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-plot/src/plots/patch.rs")}],verification:&[BuiltinEvidenceReference{kind:BuiltinEvidenceKind::UnitTest,label:"Rectangle geometry",location:"crates/runmat-plot/src/plots/patch.rs::tests"}],notes:&[]},introduced:None,status:None};
