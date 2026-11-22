use super::{LINK, PLACEMENT};
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{CallInference, CallRequest, EffectKind, ExceptionFact, InferenceDiagnostic};
use runmat_types::{ValueFact, ValueKindFact};

const BASE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "baseException",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The original scalar MException.",
};
const CAUSE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "causeException",
    description: "Scalar MException to append at the end of the cause cell.",
    ..BASE
};

pub const MEXCEPTION_ADD_CAUSE_OUTPUT_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.MEXCEPTION.ADD_CAUSE_OUTPUT",
    identifier: Some("RunMat:MException:AddCauseOutputs"),
    when: "More than one output is requested.",
    message: "addCause returns at most one exception",
};
pub const MEXCEPTION_ADD_CAUSE_INPUT_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.MEXCEPTION.ADD_CAUSE_INPUT",
    identifier: Some("RunMat:MException:AddCauseInput"),
    when:
        "The method does not receive exactly two scalar MException values, including the receiver.",
    message: "addCause requires a base exception and one cause exception",
};

pub const MEXCEPTION_ADD_CAUSE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "baseException = addCause(baseException, causeException)",
        inputs: &[BASE, CAUSE],
        outputs: &[BuiltinParamDescriptor {
            description: "The updated exception. Both input values stay unchanged.",
            ..BASE
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[
        MEXCEPTION_ADD_CAUSE_INPUT_ERROR,
        MEXCEPTION_ADD_CAUSE_OUTPUT_ERROR,
    ],
};

pub(super) const ADD_CAUSE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "MException.addCause" },
    category: "diagnostics",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("MException.addCause"),
        summary: "Append a related exception to an MException.",
        description: "Use `base = addCause(base, cause)` or `base = base.addCause(cause)` to append a related exception. The returned value keeps the cause order, nested causes, and its original stack. Both inputs are unchanged.",
        keywords: &["exception", "cause", "catch", "rethrow"],
        related: &["error", "MException", "MException.throw", "rethrow"],
        sections: &[BuiltinDocumentationSection {
            heading: "Local execution and transport",
            paragraphs: &[
                "Use a constructed or caught exception for either input.",
                "Appending a cause requires ordinary host allocation. Cause lists survive local rethrow and ordinary selected value transport. Managed or durable transport and direct remote failure reports do not support attached causes.",
            ],
        }],
        examples: &[BuiltinExample {
            id: "caught-cause",
            title: "Attach one caught exception to another",
            program: "try\n    error('Example:Base', 'main failure');\ncatch base\n    try\n        error('Example:Cause', 'related failure');\n    catch cause\n        updated = addCause(base, cause);\n    end\nend\n",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(isempty(base.cause)); assert(numel(updated.cause) == 1);",
            },
        }],
        links: &[BuiltinDocumentationLink {
            label: "MATLAB R2026a addCause",
            target: BuiltinDocumentationLinkTarget::External(
                "https://www.mathworks.com/help/releases/R2026a/matlab/ref/mexception.addcause.html",
            ),
        }],
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &MEXCEPTION_ADD_CAUSE_DESCRIPTOR,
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
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let input_error = MEXCEPTION_ADD_CAUSE_INPUT_ERROR;
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 2 {
        diagnostics.push(InferenceDiagnostic::error(
            input_error.code,
            input_error.message,
        ));
    } else {
        for (index, fact) in request.arguments.iter().enumerate() {
            if !matches!(
                fact.kind,
                ValueKindFact::Exception(_) | ValueKindFact::Unknown
            ) {
                diagnostics.push(argument_error(input_error.code, input_error.message, index));
            }
        }
    }
    let identifier = request.arguments.first().and_then(|fact| match &fact.kind {
        ValueKindFact::Exception(exception) => exception.identifier.clone(),
        _ => None,
    });
    finish_fixed_outputs(
        entry,
        request,
        vec![ValueFact::scalar(ValueKindFact::Exception(ExceptionFact {
            identifier,
        }))],
        diagnostics,
    )
}
