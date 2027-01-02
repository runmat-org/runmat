use super::{LINK, PLACEMENT};
use crate::catalog::inference::{argument_error, character_row_or_empty, finish_fixed_outputs};
use crate::diagnostic_identifier::is_exception_identifier;
use crate::*;
use runmat_types::{
    CallInference, CallRequest, EffectKind, ExceptionFact, InferenceDiagnostic, LiteralValue,
    ValueFact, ValueKindFact,
};

const ID: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "errID",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "An empty identifier or a qualified name such as 'Project:InvalidInput'.",
};
const MESSAGE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "msg",
    description: "Scalar text with the exception message or format specification.",
    ..ID
};
const REPLACEMENTS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "A1,...,An",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Text or numeric scalars that fill the message's conversion specifiers.",
};
const EXCEPTION: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "exception",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A scalar MException.",
};

pub const MEXCEPTION_BAD_IDENTIFIER: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.MEXCEPTION.BAD_IDENTIFIER",
    identifier: Some("MATLAB:MException:badIdentifier"),
    when: "A nonempty exception identifier must be a qualified name.",
    message: "Invalid exception identifier.",
};
pub const MEXCEPTION_CONSTRUCTOR_INPUT_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.MEXCEPTION.CONSTRUCTOR_INPUT",
    identifier: Some("RunMat:MException:InvalidInput"),
    when:
        "The identifier, message, or a replacement does not meet the constructor's input contract.",
    message: "MException requires an empty or qualified identifier and a scalar text message",
};
pub const MEXCEPTION_CONSTRUCTOR_OUTPUT_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.MEXCEPTION.CONSTRUCTOR_OUTPUT",
    identifier: Some("RunMat:MException:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "MException returns at most one exception",
};
pub const MEXCEPTION_THROW_INPUT_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.MEXCEPTION.THROW_INPUT",
    identifier: Some("RunMat:MException:ThrowInput"),
    when: "The call does not supply exactly one scalar MException.",
    message: "throw requires one scalar MException",
};
pub const MEXCEPTION_THROW_OUTPUT_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.MEXCEPTION.THROW_OUTPUT",
    identifier: Some("RunMat:MException:ThrowOutputs"),
    when: "An explicit output is requested.",
    message: "throw does not return a value",
};

pub const MEXCEPTION_CONSTRUCTOR_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "exception = MException(errID, msg)",
            inputs: &[ID, MESSAGE],
            outputs: &[EXCEPTION],
        },
        BuiltinSignatureDescriptor {
            label: "exception = MException(errID, msg, A1, ..., An)",
            inputs: &[ID, MESSAGE, REPLACEMENTS],
            outputs: &[EXCEPTION],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        MEXCEPTION_BAD_IDENTIFIER,
        MEXCEPTION_CONSTRUCTOR_INPUT_ERROR,
        MEXCEPTION_CONSTRUCTOR_OUTPUT_ERROR,
    ],
};
pub const MEXCEPTION_THROW_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "throw(exception)",
        inputs: &[EXCEPTION],
        outputs: &[],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[MEXCEPTION_THROW_INPUT_ERROR, MEXCEPTION_THROW_OUTPUT_ERROR],
};

const CONTRACT: BuiltinContractDeclaration = BuiltinContractDeclaration {
    maturity: BuiltinContractMaturity::Incomplete,
    inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_constructor)),
    compatibility: BuiltinCompatibility::Matlab,
    async_behavior: BuiltinAsyncBehavior::MaySuspend,
    purity: BuiltinPurity::Impure,
    semantic_kind: BuiltinSemanticKind::General,
    workspace_effect: None,
    environment_effect: None,
    effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
    capabilities: &[],
};

pub(super) const CONSTRUCTOR_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "MException" },
    category: "diagnostics",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("MException"),
        summary: "Construct an exception with an identifier and a message.",
        description: "Construct an exception value without raising it. Supply a colon-separated identifier and a message. Use an empty identifier for an exception without a code. Add scalar text or numeric replacement values to format the message. The new exception has an empty stack and no attached causes.",
        keywords: &["exception", "diagnostics", "error handling"],
        related: &["MException.addCause", "MException.throw", "rethrow"],
        status: Some(BuiltinDocumentationStatus::Partial),
        sections: &[BuiltinDocumentationSection {
            heading: "Execution policy",
            paragraphs: &["Construction requires ordinary host allocation. Correction objects and full exception-class method coverage are not available."],
        }],
        examples: &[BuiltinExample {
            id: "formatted-message",
            title: "Prepare a formatted error message",
            program: "e = MException('Example:BadIndex', 'Index %d is invalid.', 7);",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(strcmp(e.message, 'Index 7 is invalid.')); assert(isempty(e.stack) && isempty(e.cause));",
            },
        }],
        links: &[BuiltinDocumentationLink {
            label: "MATLAB R2026a MException",
            target: BuiltinDocumentationLinkTarget::External(
                "https://www.mathworks.com/help/releases/R2026a/matlab/ref/mexception.html",
            ),
        }],
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &MEXCEPTION_CONSTRUCTOR_DESCRIPTOR,
    contract: CONTRACT,
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: false,
};

pub(super) const RETHROW_METHOD: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "MException.rethrow" },
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("MException.rethrow"),
        summary: "Raise a caught exception with its original stack.",
        description: "Use `e.rethrow()` inside a catch block to preserve the original diagnostic and call stack.",
        keywords: &["exception", "rethrow"],
        status: Some(BuiltinDocumentationStatus::Partial),
        examples: &[BuiltinExample {
            id: "preserve-stack",
            title: "Rethrow a caught exception",
            program: "try; error('Example:BadIndex','Invalid index'); catch e; e.rethrow(); end",
            ..THROW_ENTRY.documentation.examples[0]
        }],
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "rethrow(exception)",
            inputs: &[EXCEPTION],
            outputs: &[],
        }],
        completion_policy: BuiltinCompletionPolicy::MethodOnly,
        ..super::RETHROW_DESCRIPTOR
    },
    extensions: &[],
    ..super::RETHROW_CATALOG_ENTRY
};

pub(super) const THROW_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "MException.throw" },
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("MException.throw"),
        summary: "Raise an exception at the current call site.",
        description: "Call `throw(e)` or `e.throw()` to raise the exception. The raised value keeps its identifier, message, and attached causes. Its new stack starts at the throw call. Use `rethrow` to retain the stack of a caught exception.",
        keywords: &["exception", "throw", "catch"],
        related: &["MException", "rethrow"],
        status: Some(BuiltinDocumentationStatus::Partial),
        sections: &[BuiltinDocumentationSection {
            heading: "Execution policy",
            paragraphs: &["Creating the raised diagnostic and capturing its new stack require ordinary host allocation."],
        }],
        examples: &[BuiltinExample {
            id: "raise-constructed-value",
            title: "Throw a prepared exception",
            program: "e = MException('Example:BadIndex', 'The index is invalid.');\nthrow(e);",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::ExpectedError { identifier: "Example:BadIndex" },
        }],
        links: &[BuiltinDocumentationLink {
            label: "MATLAB throw",
            target: BuiltinDocumentationLinkTarget::External(
                "https://www.mathworks.com/help/matlab/ref/mexception.throw.html",
            ),
        }],
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &MEXCEPTION_THROW_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_throw)),
        async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        effects: &[EffectKind::MayThrow],
        ..CONTRACT
    },
    suppress_auto_output: true,
    ..CONSTRUCTOR_ENTRY
};

fn infer_constructor(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let error = MEXCEPTION_CONSTRUCTOR_INPUT_ERROR;
    let mut diagnostics = Vec::new();
    if request.arguments.len() < 2 {
        diagnostics.push(InferenceDiagnostic::error(error.code, error.message));
    }
    for (index, fact) in request.arguments.iter().take(2).enumerate() {
        let valid = match fact.kind {
            ValueKindFact::Unknown => true,
            ValueKindFact::String => !fact.shape.is_definitely_nonscalar(),
            ValueKindFact::Character => character_row_or_empty(&fact.shape),
            _ => false,
        };
        if !valid {
            diagnostics.push(argument_error(error.code, error.message, index));
        }
    }
    let identifier = match request.literals.literal_args.first() {
        Some(LiteralValue::Character(text) | LiteralValue::String(text))
            if is_exception_identifier(text) =>
        {
            Some(text.clone())
        }
        Some(LiteralValue::Character(_) | LiteralValue::String(_)) => {
            diagnostics.push(argument_error(
                MEXCEPTION_BAD_IDENTIFIER.code,
                MEXCEPTION_BAD_IDENTIFIER.message,
                0,
            ));
            None
        }
        _ => None,
    };
    finish_fixed_outputs(
        entry,
        request,
        vec![ValueFact::scalar(ValueKindFact::Exception(ExceptionFact {
            identifier,
        }))],
        diagnostics,
    )
}

fn infer_throw(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let error = MEXCEPTION_THROW_INPUT_ERROR;
    let diagnostics = if matches!(
        request.arguments.as_slice(),
        [argument] if matches!(argument.kind, ValueKindFact::Exception(_) | ValueKindFact::Unknown)
    ) {
        Vec::new()
    } else {
        vec![InferenceDiagnostic::error(error.code, error.message)]
    };
    finish_fixed_outputs(entry, request, Vec::new(), diagnostics)
}

pub(super) const CALLER_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity {
        name: "MException.throwAsCaller",
    },
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("MException.throwAsCaller"),
        summary: "Raise an exception at the caller's location.",
        description:
            "Call `throwAsCaller(e)` to omit the function raising the exception from its stack.",
        status: Some(BuiltinDocumentationStatus::Partial),
        keywords: &["exception", "throwAsCaller"],
        examples: &[BuiltinExample {
            id: "example",
            title: "Raise an error at the calling site",
            program: "throwAsCaller(MException('Example:BadIndex','Invalid index'));",
            verification: BuiltinExampleVerification::ExpectedError {
                identifier: "Example:BadIndex",
            },
            ..THROW_ENTRY.documentation.examples[0]
        }],
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "throwAsCaller(exception)",
            inputs: &[EXCEPTION],
            outputs: &[],
        }],
        ..MEXCEPTION_THROW_DESCRIPTOR
    },
    ..THROW_ENTRY
};

pub(super) const REPORT_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity {name:"MException.getReport"},
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title:Some("MException.getReport"),
        summary:"Format a caught exception as text.",
        description:"Use `getReport(e, 'basic')` for the message or `getReport(e, 'extended')` for stack frames and causes. The text renderer accepts the Hyperlinks option and emits plain text.",
        status:Some(BuiltinDocumentationStatus::Partial),
        keywords:&["exception","getReport"],
        examples: &[BuiltinExample {
            id: "example",
            title: "Read the exception message",
            program: "e=MException('Example:BadIndex','Invalid index'); msg=getReport(e,'basic');",
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(~isempty(strfind(msg,'Invalid index')));",
            },
            ..THROW_ENTRY.documentation.examples[0]
        }],
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &BuiltinDescriptor {
        signatures:&[BuiltinSignatureDescriptor {
            label:"report = getReport(exception, ...)",
            inputs:&[EXCEPTION,BuiltinParamDescriptor::optional("style","Report style."),BuiltinParamDescriptor::options(1,"Hyperlinks setting.")],
            outputs:&[BuiltinParamDescriptor {name:"report",ty:BuiltinParamType::Any,description:"Character row containing the report.",..MESSAGE}],
        }],
        errors:&[],
        ..MEXCEPTION_THROW_DESCRIPTOR
    },
    contract:BuiltinContractDeclaration {
        inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_report)),
        ..THROW_ENTRY.contract
    },
    suppress_auto_output:false,
    ..THROW_ENTRY
};

fn infer_report(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut output = ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue);
    output.kind = ValueKindFact::Character;
    let diagnostics = if matches!(request.arguments.len(), 1..=4) {
        vec![]
    } else {
        vec![InferenceDiagnostic::error(
            "RM-CATALOG-GETREPORT-ARGS",
            "Expected an exception and optional report settings.",
        )]
    };
    finish_fixed_outputs(entry, request, vec![output], diagnostics)
}
