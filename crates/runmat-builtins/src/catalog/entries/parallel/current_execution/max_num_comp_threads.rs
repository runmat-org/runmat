use crate::*;
use runmat_types::{
    CallInference, CallRequest, EffectKind, NumericClass, NumericDomain, NumericFact, ValueFact,
    ValueKindFact,
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() > 1 {
        diagnostics.push(crate::catalog::inference::argument_error(
            "RM.MAXNUMCOMPTHREADS.INVALID_INPUT",
            "maxNumCompThreads accepts zero or one input",
            1,
        ));
    }
    crate::catalog::inference::finish_fixed(
        entry,
        request,
        ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        })),
        diagnostics,
    )
}

const OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "count",
    ty: BuiltinParamType::NumericScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Current maximum for a query; previous maximum for a successful setter.",
}];
const NUMBER: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "n",
    ty: BuiltinParamType::IntegerScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Positive integer ceiling supported by the current host.",
}];
const AUTOMATIC: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "automatic",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The option 'automatic' restores this host's supported session default.",
}];
pub const MAX_NUM_COMP_THREADS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor { label:"N = maxNumCompThreads()",inputs:&[],outputs:OUTPUT },
        BuiltinSignatureDescriptor { label:"LASTN = maxNumCompThreads(n)",inputs:NUMBER,outputs:OUTPUT },
        BuiltinSignatureDescriptor { label:"LASTN = maxNumCompThreads('automatic')",inputs:AUTOMATIC,outputs:OUTPUT },
    ], output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public,
    errors:&[
        BuiltinErrorDescriptor { code:"RM.MAXNUMCOMPTHREADS.INVALID_INPUT",identifier:Some("RunMat:maxNumCompThreads:InvalidInput"),
            when:"The count, option, input count or requested output count is invalid.",message:"maxNumCompThreads expects a positive integer scalar or 'automatic'" },
        BuiltinErrorDescriptor { code:"RM.MAXNUMCOMPTHREADS.UNSUPPORTED_BACKEND",identifier:Some("RunMat:maxNumCompThreads:UnsupportedBackend"),
            when:"The selected session lacks authoritative current/automatic numerical control or an immutable host ceiling forbids the request.",message:"the numerical thread controller cannot honor this request" },
    ],
};

const INTEGER_INPUTS: &[BuiltinIntegerInputCapability] = &[BuiltinIntegerInputCapability {
    name:"n",classes:&ALL_INTEGER_CLASSES,availability:BuiltinIntegerInputAvailability::Documented,
    scalar_double:BuiltinIntegerScalarDoubleRule::Allowed,
    notes:"The reference specifies a positive integer scalar. This host decodes native integers exactly; R2026a class-by-class oracle coverage remains pending.",
}];
const INTEGER_CAPABILITIES: &[BuiltinIntegerCapabilityDescriptor] = &[BuiltinIntegerCapabilityDescriptor {
    form:"maxNumCompThreads(n)",inputs:INTEGER_INPUTS,computation_domain:BuiltinIntegerComputationDomain::Structural,
    output_class:BuiltinIntegerOutputClassRule::Double,overflow:BuiltinIntegerOverflowRule::Error,
    backend:BuiltinIntegerBackendRule::HostOnly,overload:BuiltinIntegerOverloadKind::StructuralParameter,
    notes:"Positive scalar ceilings through uint32 maximum are validated from authoritative storage; invalid or wider values fail before session mutation.",
}];

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority:BuiltinDocumentationAuthority::Catalog,title:Some("maxNumCompThreads"),slug:Some("maxNumCompThreads"),
    summary:"Query or change the supported session computational-thread ceiling.",
    description:"Session-local current, previous and automatic numerical-thread policy carried by RuntimeContext.",
    keywords:&["threads","computational threads","session"],related:&["eig","eigs","parpool"],
    sections:&[
        BuiltinDocumentationSection { heading:"Calling forms",paragraphs:&[
            "maxNumCompThreads() returns the current configured maximum. maxNumCompThreads(n) selects a positive integer ceiling and returns the previous maximum. maxNumCompThreads('automatic') restores the supported session default and returns the previous maximum. The setting is shared by nested calls and later invocations in this session; a new session starts with its own default.",
            "Input, output, cancellation and controller checks complete before a setting changes. Unsupported requests leave the current setting unchanged. This implementation accepts positive host scalars through uint32 maximum; wider values report an input error.",
        ] },
        BuiltinDocumentationSection { heading:"Current numerical authority",paragraphs:&[
            "The portable session defaults to one computational thread. Explicit ceilings reach the dense-EVD owner. A larger ceiling is an upper bound; it does not promise parallel speedup or enlarge a CPU grant. The controlled generalized-EVD path is sequential.",
            "The session preference and immutable host ceiling are separate. Current and previous readback report their effective minimum. Restoring automatic clears the preference and preserves the host restriction. An exact host cap of one gives a known effective value even when the linked provider's native automatic count is unknown. Other host caps cannot substitute for missing native readback.",
            "Native non-macOS BLAS/LAPACK builds capture the linked OpenBLAS maximum for sequential and pthread builds. Foreign changes to that maximum make automatic query or reset fail. An OpenMP build can replace the getter value at kernel entry; its native automatic count remains unsupported. An exact one-thread host cap uses the controlled portable route. No process-global BLAS setting or environment variable changes.",
            "On macOS 15 and later, when the linked system interface is available, an exact one-thread ceiling uses Accelerate's Single model for each LAPACK generalized-EVD call, including the workspace query. The owning calculation thread restores its earlier model immediately afterward. An actually observed Single model at session initialization supplies a one-thread automatic default. Accelerate's adaptive model exposes no numeric maximum; ordinary query and setters still refuse in that case unless the host already enforces exactly one thread. Systems without the interface use the controlled portable route for explicit caps.",
            "This checkpoint controls the checked RunMat numerical path. External solvers, foreign libraries, provider internals and independently admitted FEA/meshing pools have separate owners and are not advertised as honoring arbitrary n. A session-wide controller covering those routes remains required before full compatibility can be claimed.",
            "Direct and Graph worker invocations that start a fresh runtime initialize their own policy from the backend. They do not copy the submitting session's preference or retain changes for a later invocation. This API does not resize parpool worker processes or change their resource grants.",
            "The R2026a reference describes MATLAB's default using physical cores. RunMat's provider-specific default can differ. Owned dense factorization and solve kernels are sequential. Contextless Rust BLAS/LAPACK helpers have no session policy. Complete backend coverage, wider-input oracle coverage and broader worker/session propagation semantics remain open. This API does not resize parpool worker processes.",
        ] },
    ],
    examples:&[BuiltinExample { id:"session-thread-ceiling",title:"Restore a session ceiling",program:"before=maxNumCompThreads(2); current=maxNumCompThreads(); previous=maxNumCompThreads('automatic');",
        display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Portable,
        fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,
        verification:BuiltinExampleVerification::Assertions { source:"assert(before>=1); assert(current==2); assert(previous==2);" } }],
    example_exemption:None,faqs:&[],links:&[BuiltinDocumentationLink { label:"MathWorks R2026a reference",target:BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/matlab/ref/maxnumcompthreads.html") }],media:&[],
    evidence:BuiltinDocumentationEvidence { implementation:&[BuiltinDocumentationLink { label:"Session numerical policy",target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/context/numerical_threads.rs") }],
        verification:&[BuiltinEvidenceReference { kind:BuiltinEvidenceKind::IntegrationTest,label:"Session language policy fixture",location:"crates/runmat-core/src/tests.rs::computational_threads_follow_the_canonical_session_context" }],notes:&["Source-only partial compatibility checkpoint; numerical backend and native automatic authority gaps remain explicit."] },
    introduced:None,status:Some(BuiltinDocumentationStatus::Partial),
};

pub const MAX_NUM_COMP_THREADS_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "maxNumCompThreads",
    },
    category: "parallel",
    documentation: DOCUMENTATION,
    descriptor: &MAX_NUM_COMP_THREADS_DESCRIPTOR,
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
            EffectKind::EnvironmentRead,
            EffectKind::EnvironmentWrite,
            EffectKind::MayThrow,
        ],
        capabilities: &[],
    },
    placement: super::CURRENT_PLACEMENT,
    link: super::CURRENT_LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: false,
};
