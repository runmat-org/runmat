use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, EffectKind, FactJoin, LiteralValue, ShapeFact,
    StorageFact, ValueFact, ValueKindFact,
};

const URL: BuiltinParamDescriptor = parameter(
    "address",
    BuiltinParamType::StringScalar,
    BuiltinParamArity::Required,
    "Web address, HTML file, or text:// URL as a character vector or string scalar.",
);
const OPTIONS: BuiltinParamDescriptor = parameter(
    "options",
    BuiltinParamType::StringScalar,
    BuiltinParamArity::Variadic,
    "'-browser', '-new', '-noaddressbox', or '-notoolbar'.",
);
const STATUS: BuiltinParamDescriptor = parameter(
    "status",
    BuiltinParamType::NumericScalar,
    BuiltinParamArity::Required,
    "0 if accepted, 1 if the desktop reports no handler, or 2 if it fails or cannot confirm the launch.",
);
const HANDLE: BuiltinParamDescriptor = parameter(
    "viewer",
    BuiltinParamType::Any,
    BuiltinParamArity::Required,
    "The selected HTML Viewer tab handle, or [] for an external launch.",
);
const CURRENT_URL: BuiltinParamDescriptor = parameter(
    "url",
    BuiltinParamType::StringScalar,
    BuiltinParamArity::Required,
    "The current Viewer URL, or an empty character array for an external launch.",
);

const fn parameter(
    name: &'static str,
    ty: BuiltinParamType,
    arity: BuiltinParamArity,
    description: &'static str,
) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty,
        arity,
        default: None,
        description,
    }
}

const fn signature(
    label: &'static str,
    inputs: &'static [BuiltinParamDescriptor],
    outputs: &'static [BuiltinParamDescriptor],
) -> BuiltinSignatureDescriptor {
    BuiltinSignatureDescriptor {
        label,
        inputs,
        outputs,
    }
}

const ARGUMENT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.WEB.ARGUMENT",
    identifier: Some("RunMat:web:InvalidArgument"),
    when: "Address, option, or requested output count is invalid.",
    message: "invalid web arguments",
};
const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        signature("web()", &[], &[]),
        signature("web(address, options...)", &[URL, OPTIONS], &[]),
        signature("status = web()", &[], &[STATUS]),
        signature(
            "status = web(address, options...)",
            &[URL, OPTIONS],
            &[STATUS],
        ),
        signature("[status, viewer] = web()", &[], &[STATUS, HANDLE]),
        signature(
            "[status, viewer] = web(address, options...)",
            &[URL, OPTIONS],
            &[STATUS, HANDLE],
        ),
        signature(
            "[status, viewer, url] = web()",
            &[],
            &[STATUS, HANDLE, CURRENT_URL],
        ),
        signature(
            "[status, viewer, url] = web(address, options...)",
            &[URL, OPTIONS],
            &[STATUS, HANDLE, CURRENT_URL],
        ),
    ],
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        ARGUMENT,
        BuiltinErrorDescriptor {
            code: "RM.WEB.EXTERNAL_UNAVAILABLE",
            identifier: Some("RunMat:host:ExternalWebUnavailable"),
            when: "The selected host has no external browser launcher for this route.",
            message: "external browser launch unavailable",
        },
        BuiltinErrorDescriptor {
            code: "RM.WEB.VIEWER_UNAVAILABLE",
            identifier: Some("RunMat:host:WebViewerUnavailable"),
            when: "The selected host has no HTML Viewer presenter.",
            message: "HTML Viewer unavailable",
        },
    ],
};

fn literal(request: &CallRequest, index: usize) -> Option<&str> {
    match request.literals.literal_args.get(index) {
        Some(
            LiteralValue::Character(value)
            | LiteralValue::String(value)
            | LiteralValue::Keyword(value),
        ) => Some(value),
        _ => None,
    }
}

fn text_argument(value: &ValueFact) -> bool {
    if value.kind != ValueKindFact::Character {
        return super::text(value);
    }
    super::super::text_input::character_container(&value.shape)
        && value.shape.known_dims().is_none_or(|dims| {
            value.shape.element_count() == Some(0)
                || dims
                    .iter()
                    .take(2)
                    .any(|extent| extent.is_none_or(|n| n == 1))
        })
}

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    for (index, argument) in request.arguments.iter().enumerate() {
        if !text_argument(argument) {
            diagnostics.push(argument_error(
                ARGUMENT.code,
                "expected a character vector or string scalar",
                index,
            ));
        } else if index != 0
            && literal(request, index).is_some_and(|option| {
                !matches!(option, "-browser" | "-new" | "-noaddressbox" | "-notoolbar")
            })
        {
            diagnostics.push(argument_error(
                ARGUMENT.code,
                "unknown browser option",
                index,
            ));
        }
    }
    let forced =
        (1..request.arguments.len()).find(|&index| literal(request, index) == Some("-browser"));
    let scheme = literal(request, 0).and_then(|address| address.split_once(':'));
    let inline = scheme.is_some_and(|(scheme, _)| scheme.eq_ignore_ascii_case("text"));
    if let (true, Some(option_index)) = (inline, forced) {
        diagnostics.push(argument_error(
            ARGUMENT.code,
            "inline HTML requires the HTML Viewer",
            option_index,
        ));
    }
    let external = forced.is_some()
        || scheme.is_some_and(|(scheme, _)| {
            ["http", "https", "mailto"]
                .iter()
                .any(|known| scheme.eq_ignore_ascii_case(known))
        });
    let status = super::double_scalar();
    let empty_shape = ShapeFact::from(vec![Some(0), Some(0)]);
    let empty_handle =
        ValueFact::proven(status.kind.clone(), empty_shape.clone(), StorageFact::Dense);
    let empty_url = ValueFact::proven(ValueKindFact::Character, empty_shape, StorageFact::Dense);
    let viewer_url = ValueFact::proven(
        ValueKindFact::Character,
        ShapeFact::from(vec![None, None]),
        StorageFact::Dense,
    );
    let result = if external {
        vec![status, empty_handle, empty_url]
    } else {
        let url = match request.arguments.first().map(|arg| &arg.kind) {
            None | Some(ValueKindFact::Character) => viewer_url,
            Some(ValueKindFact::String) if inline => ValueFact::scalar(ValueKindFact::String),
            Some(ValueKindFact::String | ValueKindFact::Unknown) => {
                viewer_url.join(&ValueFact::scalar(ValueKindFact::String))
            }
            _ => ValueFact::unknown(DynamicReason::RuntimeValue),
        };
        vec![status, ValueFact::unknown(DynamicReason::RuntimeValue), url]
    };
    finish_fixed_outputs(entry, request, result, diagnostics)
}

pub(super) const ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "web" },
    descriptor: &DESCRIPTOR,
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("web"),
        slug: Some("web"),
        summary: "Open a link through the selected browser or HTML Viewer host.",
        description: "Call `web('https://www.mathworks.com')` to ask the selected host to open a link. Use `status = web(address)` to check whether the host accepted the launch.",
        keywords: &["web", "browser", "URL", "HTML Viewer"],
        related: &["open", "webread", "close"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Open a link",
                paragraphs: &[
                    "HTTP, HTTPS, and mailto links use the selected external launcher. Interactive RunMat CLI sessions on macOS and Windows can use the system handler. On Linux, run the CLI from a local X11 or Wayland desktop with an XDG OpenURI portal on the standard user session bus. Browser integrations need an application that supplies a launcher. Headless sessions and workers without a launcher report that the operation is unavailable.",
                    "A launcher returns 0 when the desktop accepts the request, 1 when the desktop reports that no handler is available, or 2 when the launch fails or the desktop cannot confirm it. The optional Viewer handle and URL are empty for every external launch.",
                    "On Linux, OpenURI version 5 or later can report that no handler is available. Older versions can show a chooser and return 2 when you dismiss it. Some portal versions acknowledge the request even when the application fails to start. Status 0 confirms the desktop's acknowledgement; it cannot confirm that the application started or the page loaded.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Open local content",
                paragraphs: &[
                    "A host with an HTML Viewer presenter can show a local HTML file or a text:// address. With no inputs, `web` selects the most recent Viewer or opens a blank tab. `-new` requests a new tab; `-noaddressbox` hides the address box and `-notoolbar` hides both controls on newly created tabs. Use `close(viewer)` to close a returned tab on its owning session.",
                    "A Viewer presenter can receive a primary document of up to 16 MiB. Related assets need separate host support. The CLI does not install an HTML Viewer.",
                    "In an interactive macOS terminal, call `web('report.html','-browser')` to open a local report in your default web browser. On a local Linux desktop with OpenURI portal version 3 or later, the command asks the desktop to let you choose a browser for the selected HTML file. RunMat supplies a read-only opened file to the portal. The file must be a regular HTML, HTM, or XHTML file that the selected filesystem can expose as a stable native path. A sealed workspace or virtual filesystem cannot export a file this way. The standard Windows CLI launcher accepts external URLs only.",
                    "You can also pass an absolute local URL such as `file:///home/you/report.html`. The Linux file chooser cannot carry a query or fragment; remove either from the URL before calling `web`. Desktop local projects use a confined filesystem and do not export local files through this route.",
                ],
            },
        ],
        example_exemption: Some("Opening a browser requires a selected application and may change the user's desktop. Tests use selected in-process hosts without launching a browser."),
        links: &[
            BuiltinDocumentationLink {
                label: "MathWorks R2026a web reference",
                target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/matlab/ref/web.html"),
            },
            BuiltinDocumentationLink {
                label: "Linux XDG OpenURI portal",
                target: BuiltinDocumentationLinkTarget::External("https://flatpak.github.io/xdg-desktop-portal/docs/doc-org.freedesktop.portal.OpenURI.html"),
            },
        ],
        evidence: BuiltinDocumentationEvidence {
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Selected launcher, output prefixes and typed Viewer routes",
                location: "crates/runmat-runtime/src/context/host_web/invocation.rs",
            }],
            ..BuiltinDocumentationEvidence::EMPTY
        },
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        effects: &[
            EffectKind::FilesystemRead,
            EffectKind::UserInterface,
            EffectKind::HostCallback,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        ..super::super::uigetdir::UIGETDIR_CATALOG_ENTRY.contract
    },
    integer_audit: Some(&BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes: "Addresses and options are text; the status is a MATLAB-compatible double scalar.",
    }),
    suppress_auto_output: true,
    ..super::super::uigetdir::UIGETDIR_CATALOG_ENTRY
};

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_types::{LiteralContext, OutputSelection, RequestedOutputCount};

    #[test]
    fn web_inference_projects_exact_browser_outputs_and_rejects_viewer_override() {
        let mut request = CallRequest {
            arguments: vec![
                ValueFact::proven(
                    ValueKindFact::Character,
                    ShapeFact::from(vec![Some(20), Some(1)]),
                    StorageFact::Dense,
                ),
                ValueFact::scalar(ValueKindFact::String),
            ],
            literals: LiteralContext::new(vec![
                LiteralValue::Character("https://example.test".into()),
                LiteralValue::String("-browser".into()),
            ]),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(3)),
        };
        let inferred = infer(&request, &ENTRY);
        assert!(inferred.diagnostics.is_empty());
        assert_eq!(inferred.outputs.len(), 3);
        assert_eq!(inferred.outputs[0], super::super::double_scalar());
        let empty = ShapeFact::from(vec![Some(0), Some(0)]);
        assert_eq!(inferred.outputs[1].shape, empty);
        assert_eq!(inferred.outputs[2].shape, empty);
        assert_eq!(inferred.outputs[2].kind, ValueKindFact::Character);

        request.literals.literal_args[0] = LiteralValue::Character("text://<p>Hi</p>".into());
        assert!(!infer(&request, &ENTRY).diagnostics.is_empty());
    }
}
