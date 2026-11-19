use super::{CURRENT_CONTEXT_ERROR, GET_CURRENT_TASK_CATALOG_ENTRY};
use crate::*;
use runmat_types::{CallInference, CallRequest, EffectKind};

const NO_OUTPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.PARALLEL.SCHEDULER_MESSAGE_OUTPUTS",
    identifier: Some("RunMat:schedulerMessages:TooManyOutputs"),
    when: "A result is requested.",
    message: "scheduler diagnostics do not return values",
};
const MESSAGE_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.PARALLEL.SCHEDULER_MESSAGE_INPUT",
    identifier: Some("RunMat:dctSchedulerMessage:InvalidInput"),
    when: "The level or format argument is missing or invalid.",
    message: "dctSchedulerMessage expects a nonnegative integer level and a format string",
};
const HANDLER_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.PARALLEL.SCHEDULER_HANDLER_INPUT",
    identifier: Some("RunMat:setSchedulerMessageHandler:InvalidInput"),
    when: "The argument is missing or is not a function handle.",
    message: "setSchedulerMessageHandler expects one function handle",
};
const HANDLER_LIFETIME: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.PARALLEL.SCHEDULER_HANDLER_LIFETIME",
    identifier: Some("RunMat:setSchedulerMessageHandler:UnretainedHandler"),
    when: "The handle is scoped to one invocation, or the program cannot select a retained callable.",
    message: "scheduler messages require a callable selected by the current program and valid beyond this invocation",
};
const MESSAGE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "dctSchedulerMessage(level,format,args...)",
        inputs: &[
            required(
                "level",
                BuiltinParamType::IntegerScalar,
                "A nonnegative whole number supplied as a double scalar.",
            ),
            required(
                "format",
                BuiltinParamType::StringScalar,
                "A format accepted by sprintf.",
            ),
            BuiltinParamDescriptor {
                name: "args",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Variadic,
                default: None,
                description: "Values substituted into the format.",
            },
        ],
        outputs: &[],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[MESSAGE_INPUT, NO_OUTPUT, CURRENT_CONTEXT_ERROR],
};
const HANDLER_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "setSchedulerMessageHandler(handler)",
        inputs: &[required(
            "handler",
            BuiltinParamType::Callable,
            "Function handle that receives one formatted character row.",
        )],
        outputs: &[],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        HANDLER_INPUT,
        HANDLER_LIFETIME,
        NO_OUTPUT,
        CURRENT_CONTEXT_ERROR,
    ],
};

const fn required(
    name: &'static str,
    ty: BuiltinParamType,
    description: &'static str,
) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let invalid = if entry.identity.name == "dctSchedulerMessage" {
        (request.arguments.len() < 2).then_some(MESSAGE_INPUT)
    } else {
        (request.arguments.len() != 1).then_some(HANDLER_INPUT)
    };
    let diagnostics = invalid
        .into_iter()
        .map(|descriptor| {
            crate::catalog::inference::argument_error(descriptor.code, descriptor.message, 0)
        })
        .collect();
    crate::catalog::inference::finish_fixed_outputs(entry, request, Vec::new(), diagnostics)
}

const EXAMPLE: BuiltinExample = BuiltinExample {
    id: "scheduler-diagnostics",
    title: "Display diagnostics for the current session",
    program: "setSchedulerMessageHandler(@disp);\ndctSchedulerMessage(4,'Prepared job %d.',17);",
    display_output: Some("Prepared job 17."),
    compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Succeeds,
};

const LINKS: &[BuiltinDocumentationLink] = &[
    BuiltinDocumentationLink {
        label: "MathWorks scheduler plugin examples",
        target: BuiltinDocumentationLinkTarget::External(
            "https://github.com/mathworks/matlab-parallel-slurm-plugin/blob/main/independentSubmitFcn.m",
        ),
    },
    BuiltinDocumentationLink {
        label: "MathWorks command-line cluster validation",
        target: BuiltinDocumentationLinkTarget::External(
            "https://www.mathworks.com/matlabcentral/answers/130554-how-do-i-validate-my-matlab-cluster-when-i-do-not-have-access-to-a-gui",
        ),
    },
];

const MESSAGE_DOC: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("dctSchedulerMessage"),
    slug: Some("dctSchedulerMessage"),
    summary: "Send a formatted diagnostic to the current session's scheduler message handler.",
    description: "Install a handler with setSchedulerMessageHandler, then call dctSchedulerMessage from a submit, status, or other client-side scheduler hook.",
    keywords: &["parallel", "scheduler", "diagnostics", "logging"],
    related: &["setSchedulerMessageHandler", "sprintf", "batch"],
    sections: &[BuiltinDocumentationSection {
        heading: "Select where messages go",
        paragraphs: &[
            "Use setSchedulerMessageHandler(@disp) to show messages in the current session. RunMat formats each message with sprintf and passes one character row to the handler.",
            "RunMat delivers all accepted levels to the installed handler and skips formatting when there is no handler. Installing a handler in one session leaves other sessions and newly started workers unchanged. This call never sends its text to product telemetry automatically.",
            "Handler delivery requires an unrestricted workspace. MATLAB's private level filtering and reset forms are not part of the current compatibility coverage.",
        ],
    }],
    examples: &[EXAMPLE],
    example_exemption: None,
    faqs: &[],
    links: LINKS,
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::IntegrationTest,
            label: "Selected scheduler message handler through a compiled session",
            location: "crates/runmat-core/src/tests.rs::scheduler_messages_use_the_installed_session_handler",
        }],
        notes: &[],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

const HANDLER_DOC: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("setSchedulerMessageHandler"),
    slug: Some("setSchedulerMessageHandler"),
    summary: "Install a function that receives scheduler diagnostics in this session.",
    description: "Use setSchedulerMessageHandler(@disp) to display diagnostics from dctSchedulerMessage. The current program must select a callable that can remain valid after the installing command ends.",
    related: &["dctSchedulerMessage", "disp"],
    ..MESSAGE_DOC
};

pub(super) const MESSAGE_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "dctSchedulerMessage",
    },
    documentation: MESSAGE_DOC,
    descriptor: &MESSAGE_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        effects: &[
            EffectKind::EnvironmentRead,
            EffectKind::HostCallback,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        capabilities: &[],
        ..GET_CURRENT_TASK_CATALOG_ENTRY.contract
    },
    suppress_auto_output: true,
    ..GET_CURRENT_TASK_CATALOG_ENTRY
};

pub(super) const HANDLER_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity {
        name: "setSchedulerMessageHandler",
    },
    documentation: HANDLER_DOC,
    descriptor: &HANDLER_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        effects: &[EffectKind::EnvironmentWrite, EffectKind::MayThrow],
        ..MESSAGE_ENTRY.contract
    },
    ..MESSAGE_ENTRY
};
