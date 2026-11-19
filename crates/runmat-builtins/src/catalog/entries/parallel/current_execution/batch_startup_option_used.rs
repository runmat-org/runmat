use super::{CURRENT_CONTEXT_ERROR, CURRENT_INPUT_ERROR, GET_CURRENT_TASK_CATALOG_ENTRY};
use crate::*;
use runmat_types::{CallInference, CallRequest, EffectKind, ValueFact, ValueKindFact};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = if request.arguments.is_empty() {
        Vec::new()
    } else {
        vec![crate::catalog::inference::argument_error(
            CURRENT_INPUT_ERROR.code,
            "batchStartupOptionUsed does not accept input arguments",
            0,
        )]
    };
    crate::catalog::inference::finish_fixed(
        entry,
        request,
        ValueFact::scalar(ValueKindFact::Logical),
        diagnostics,
    )
}

const OUTPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "tf",
    ty: BuiltinParamType::LogicalArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Logical scalar that is true for sessions started with the batch startup option.",
}];
const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "tf = batchStartupOptionUsed()",
        inputs: &[],
        outputs: OUTPUTS,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        CURRENT_INPUT_ERROR,
        CURRENT_CONTEXT_ERROR,
        BuiltinErrorDescriptor {
            code: "RM.PARALLEL.BATCH_STARTUP_TOO_MANY_OUTPUTS",
            identifier: Some("RunMat:batchStartupOptionUsed:TooManyOutputs"),
            when: "More than one output is requested.",
            message: "batchStartupOptionUsed returns one logical scalar",
        },
    ],
};

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("batchStartupOptionUsed"),
    slug: Some("batchStartupOptionUsed"),
    summary: "Check whether RunMat started with the batch option.",
    description: "`batchStartupOptionUsed` returns a logical scalar. It is true when the host process started with `-batch` or `--batch`, and false in ordinary CLI, Desktop, browser, and independently launched worker processes.",
    keywords: &["batch", "startup", "automation", "noninteractive"],
    related: &["batch", "input", "inputdlg"],
    sections: &[BuiltinDocumentationSection {
        heading: "Supply defaults during automation",
        paragraphs: &[
            "Use this function to choose a default instead of asking for input. Run `runmat -batch \"myscript\"` to execute a script or call a zero-argument function in the current folder or on the search path. Omit the file extension. You can also pass a quoted statement. RunMat prints the program output and exits with a nonzero status if execution fails.",
            "Startup mode stays the same through nested calls and execution within the same process. Redirecting a stream, passing a filename, or scheduling a job does not set the flag. Batch startup rejects terminal input and input dialogs.",
        ],
    }],
    examples: &[BuiltinExample {
        id: "read-startup-mode",
        title: "Read the startup mode",
        program: "tf = batchStartupOptionUsed;",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(islogical(tf) && isscalar(tf));",
        },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MathWorks R2026a reference",
        target: BuiltinDocumentationLinkTarget::External(
            "https://www.mathworks.com/help/releases/R2026a/matlab/ref/batchstartupoptionused.html",
        ),
    }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::IntegrationTest,
            label: "CLI startup mode and interaction policy",
            location: "crates/runmat-cli/tests/cli.rs::batch_startup_runs_one_statement_without_interactive_input",
        }],
        notes: &[],
    },
    introduced: None,
    status: None,
};

pub(super) const ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "batchStartupOptionUsed",
    },
    descriptor: &DESCRIPTOR,
    documentation: DOCUMENTATION,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::DynamicByDesign,
        inference_rule: BuiltinInferenceRule::Identity(crate::IdentityInferenceRule::new(infer)),
        effects: &[EffectKind::EnvironmentRead, EffectKind::MayThrow],
        capabilities: &[],
        ..GET_CURRENT_TASK_CATALOG_ENTRY.contract
    },
    ..GET_CURRENT_TASK_CATALOG_ENTRY
};
