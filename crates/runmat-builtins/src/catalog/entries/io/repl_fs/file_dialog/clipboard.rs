use crate::*;
use runmat_types::{
    CallInference, CallRequest, CapabilityRequirement, DynamicReason, EffectKind, ValueFact,
};

const ACTION: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "action",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "'copy', 'paste', or 'pastespecial'.",
};
const DATA: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "data", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required,
    default: None, description: "Character vector, nonmissing string scalar, or numeric or logical array (copied as its `mat2str` text).",
};
const TEXT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "contents",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description:
        "Character vector; empty characters when the selected host confirms no retrievable text.",
}];
const IMPORTED: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "importedcontents", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required,
    default: None, description: "Documented structure-array Import Tool result; no presenter/result transport is implemented yet.",
}];
const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "clipboard('copy',data)",
            inputs: &[ACTION, DATA],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "contents = clipboard('paste')",
            inputs: &[ACTION],
            outputs: TEXT,
        },
        BuiltinSignatureDescriptor {
            label: "importedcontents = clipboard('pastespecial')",
            inputs: &[ACTION],
            outputs: IMPORTED,
        },
    ],
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.CLIPBOARD.ARGUMENT",
            identifier: Some("RunMat:clipboard:InvalidArgument"),
            when: "Action, data (for example a cell array), arity, UTF-16 text or output count is invalid.",
            message: "invalid clipboard arguments",
        },
        BuiltinErrorDescriptor {
            code: "RM.CLIPBOARD.UNAVAILABLE",
            identifier: Some("RunMat:host:ClipboardUnavailable"),
            when: "The session has no clipboard, or the operating-system clipboard cannot be opened.",
            message: "selected clipboard host unavailable",
        },
        BuiltinErrorDescriptor {
            code: "RM.CLIPBOARD.PERMISSION",
            identifier: Some("RunMat:host:ClipboardPermissionDenied"),
            when: "The browser bridge reports NotAllowedError or SecurityError.",
            message: "selected clipboard host denied permission",
        },
        BuiltinErrorDescriptor {
            code: "RM.CLIPBOARD.FAILED",
            identifier: Some("RunMat:host:ClipboardFailed"),
            when: "The host or operating-system clipboard rejects the read or write.",
            message: "clipboard operation failed",
        },
        BuiltinErrorDescriptor {
            code: "RM.CLIPBOARD.RESPONSE",
            identifier: Some("RunMat:clipboard:InvalidHostResponse"),
            when: "A read receives a write acknowledgement or a write receives text.",
            message: "clipboard response differs from action",
        },
        BuiltinErrorDescriptor {
            code: "RM.CLIPBOARD.IMPORT",
            identifier: Some("RunMat:clipboard:ImportToolUnavailable"),
            when:
                "pastespecial requires the unimplemented selected Import Tool and result transport.",
            message: "clipboard Import Tool unavailable",
        },
    ],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let count = request.arguments.len();
    let action = request.literals.literal_string_at(0);
    let expected = match action.as_deref() {
        Some("copy") => Some(2),
        Some("paste" | "pastespecial") => Some(1),
        _ => None,
    };
    let diagnostics =
        if !entry.descriptor.accepts_input_count(count) || expected.is_some_and(|n| n != count) {
            vec![crate::catalog::inference::argument_error(
                "RM.CLIPBOARD.ARITY",
                "clipboard copy requires data, while paste and pastespecial take only the action",
                0,
            )]
        } else {
            vec![]
        };
    let outputs = if count == 2 || action.as_deref() == Some("copy") {
        vec![]
    } else {
        vec![ValueFact::unknown(DynamicReason::RuntimeValue)]
    };
    crate::catalog::inference::finish_fixed_outputs(entry, request, outputs, diagnostics)
}

pub(in super::super) const CLIPBOARD_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "clipboard" },
    descriptor: &DESCRIPTOR,
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog, title: Some("clipboard"), slug: Some("clipboard"),
        summary: "Copy text or numeric data to, or read text from, the selected application clipboard.",
        description: "Use `clipboard('copy','results')` to copy text and `text = clipboard('paste')` to read it. The RunMat CLI uses the operating-system clipboard; RunMat Desktop and browser applications use the clipboard of their window.",
        keywords: &["clipboard", "copy", "paste", "host"], related: &["inputdlg", "questdlg", "importdata"],
        sections: &[
            BuiltinDocumentationSection { heading: "Text calling forms", paragraphs: &[
                "Copy accepts a character vector, a nonmissing string scalar, or a numeric or logical array and returns no outputs. A numeric or logical array is copied as its `mat2str` text: `clipboard('copy',[1 2;3 4])` places `[1 2;3 4]` on the clipboard, `pi` places `3.14159265358979`, and `[true false]` places `[true false]`. gpuArray data is gathered first. Paste returns a character row; a successful host report of no retrievable text returns empty characters. Invalid action, shape, malformed UTF-16, input count and output count are refused before host effects. Text is not reformatted or printed to the console.",
                "The host owns its actual capacity and permission rules. Current host transport/text allocation requires an unrestricted workspace; managed finite calls fail before host access. No artificial clipboard-size compatibility limit is imposed.",
            ] },
            BuiltinDocumentationSection { heading: "Selected host and platform behavior", paragraphs: &[
                "Scripts and the REPL started from the RunMat CLI read and write the operating-system clipboard as plain text. On Linux this needs a graphical display session; without one, clipboard reports ClipboardUnavailable. Parallel workers have no clipboard.",
                "An embedding application supplies clipboard authority through its existing session host. Browser SDK users install setClipboardHandler on that same host. Browser Desktop execution commonly runs in a Worker, while clipboard permission and user activation belong to the Window. The application must use its out-of-queue Window bridge. Runtime does not call navigator.clipboard from the Worker or create an ambient operating-system fallback.",
                "A missing bridge, permission denial, failed transport or rejected operation is an error. It is not converted to empty text. A null text response is reserved for a successful observation of no retrievable text. Browser NotAllowedError and SecurityError produce ClipboardPermissionDenied without echoing clipboard data. Other host errors retain their existing Runtime error ownership.",
                "Cancellation retires pending host requests and discards late reads. Hosts must stop queued writes when the supplied signal aborts. If the platform already accepted a write, cancellation cannot undo that effect or promise that the clipboard is unchanged. The default native CLI and portable workers have no installed clipboard presenter; they report unavailable. No real user clipboard is accessed by the test fixtures.",
            ] },
            BuiltinDocumentationSection { heading: "Remaining documented forms", paragraphs: &[
                "clipboard('pastespecial') imports through the interactive Import Tool and returns its structure-array result. RunMat has no Import Tool yet, so the form reports ImportToolUnavailable before any host access.",
                "Reference: www.mathworks.com/help/matlab/ref/clipboard.html.",
            ] },
        ],
        example_exemption: Some("Examples require an explicitly selected clipboard host. Verification uses isolated fake hosts and never accesses a user's clipboard."),
        evidence: BuiltinDocumentationEvidence {
            verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Selected fake clipboard host and cancellation", location: "crates/runmat-runtime/src/builtins/io/repl_fs/clipboard/tests.rs" },
                BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "CLI session clipboard through a stand-in backend", location: "crates/runmat-cli/src/commands/session/clipboard/tests.rs" }],
            ..BuiltinDocumentationEvidence::EMPTY
        },
        links: &[BuiltinDocumentationLink { label: "MathWorks R2026a clipboard reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/matlab/ref/clipboard.html") }],
        status: Some(BuiltinDocumentationStatus::Partial), ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        capabilities: &[CapabilityRequirement::HostRuntime],
        effects: &[EffectKind::EnvironmentRead, EffectKind::EnvironmentWrite, EffectKind::HostCallback, EffectKind::MaySuspend, EffectKind::MayThrow],
        ..super::super::uigetdir::UIGETDIR_CATALOG_ENTRY.contract
    },
    integer_capabilities: &[BuiltinIntegerCapabilityDescriptor {
        form: "clipboard('copy',data)",
        inputs: &[BuiltinIntegerInputCapability { name: "data", classes: &ALL_INTEGER_CLASSES, availability: BuiltinIntegerInputAvailability::Rejected, scalar_double: BuiltinIntegerScalarDoubleRule::Rejected,
            notes: "Numeric clipboard formatting is documented by MATLAB but remains unimplemented; integer payloads are refused before host access." }],
        computation_domain: BuiltinIntegerComputationDomain::FunctionSpecific, output_class: BuiltinIntegerOutputClassRule::NotApplicable,
        overflow: BuiltinIntegerOverflowRule::EvidenceOpen, backend: BuiltinIntegerBackendRule::HostOnly,
        overload: BuiltinIntegerOverloadKind::FunctionSpecific, notes: "Text-only selected-host checkpoint; no numeric representation is guessed.",
    }], integer_audit: None,
    ..super::super::uigetdir::UIGETDIR_CATALOG_ENTRY
};
