use super::contract::{FOREIGN_LINK, HOST_PLACEMENT};
use super::descriptor::{
    scalar_text, NATIVE_FFI_ERROR_HOST_UNAVAILABLE, NATIVE_FFI_ERROR_INVALID,
    NATIVE_FFI_ERROR_UNAVAILABLE,
};
use super::documentation_support::LOAD_IMPLEMENTATION;
use super::inference_support::{arity, infer_with};
use crate::*;
use runmat_types::*;

pub const LIBFUNCTIONSVIEW_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "libfunctionsview(alias)",
        inputs: &[scalar_text(
            "alias",
            "Nonempty character vector naming a loaded library.",
        )],
        outputs: &[],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            when: "The argument count is wrong, a result is requested, or the alias is not loaded in this session.",
            ..NATIVE_FFI_ERROR_INVALID
        },
        NATIVE_FFI_ERROR_HOST_UNAVAILABLE,
        NATIVE_FFI_ERROR_UNAVAILABLE,
        BuiltinErrorDescriptor {
            code: "RM.LIBFUNCTIONSVIEW.ALIAS",
            identifier: Some("RunMat:libfunctionsview:InvalidAlias"),
            when: "The input is not a nonempty character vector naming the library.",
            message: "Expected a loaded library alias.",
        },
        BuiltinErrorDescriptor {
            code: "RM.LIBFUNCTIONSVIEW.VIEWER",
            identifier: Some("RunMat:libfunctionsview:ViewerUnavailable"),
            when: "The selected native session does not provide an application viewer.",
            message: "No application viewer is selected.",
        },
    ],
};

pub const LIBFUNCTIONSVIEW_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "libfunctionsview",
    },
    category: "interop/native",
    documentation: DOCUMENTATION,
    descriptor: &LIBFUNCTIONSVIEW_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Complete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            EffectKind::EnvironmentRead,
            EffectKind::UserInterface,
            EffectKind::HostCallback,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        capabilities: &[
            CapabilityRequirement::UserInterface,
            CapabilityRequirement::NativeCode,
            CapabilityRequirement::ForeignRuntime,
        ],
    },
    placement: HOST_PLACEMENT,
    link: FOREIGN_LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: Some(&BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes: "The alias is character data. The statement publishes no language result.",
    }),
    suppress_auto_output: true,
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    arity(request, 1, Some(1), &mut diagnostics);
    if let Some(fact) = request.arguments.first() {
        let invalid = match &fact.kind {
            ValueKindFact::Unknown => false,
            ValueKindFact::Character => fact.shape.known_dims().is_some_and(|dims| {
                dims.contains(&Some(0))
                    || dims.iter().skip(2).flatten().any(|size| *size > 1)
                    || (dims.first().copied().flatten().is_some_and(|rows| rows > 1)
                        && dims.get(1).copied().flatten().is_some_and(|cols| cols > 1))
            }),
            _ => true,
        };
        if invalid {
            diagnostics.push(catalog::inference::argument_error(
                "RM-LIBFUNCTIONSVIEW-ALIAS",
                "libfunctionsview requires a nonempty character vector",
                0,
            ));
        }
    }
    infer_with(request, entry, vec![], diagnostics)
}

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("libfunctionsview"),
    slug: Some("libfunctionsview"),
    summary: "Show the signatures of a loaded C library in a new viewer tab.",
    description: "After loading a library with `loadlibrary`, call `libfunctionsview('filters')` to view the signatures registered under the alias `filters`. The command form `libfunctionsview filters` does the same thing. The statement returns no value.",
    keywords: &["libfunctionsview", "native", "shared library", "signatures", "viewer"],
    related: &["libfunctions", "loadlibrary", "calllib"],
    sections: &[BuiltinDocumentationSection {
        heading: "Library name and viewer",
        paragraphs: &[
            "Pass the registered name, without a file path or extension. If you set an alias in loadlibrary, pass that alias exactly, including case. An alias not loaded in the selected session returns an error without opening a tab. The tab lists each function's return type, name, and arguments using the same types as libfunctions(alias, '-full'). The command does not load a library or scan for additional exports.",
            "Use RunMat Desktop with its native HTML Viewer, or an embedding application that installs a compatible viewer. The stock CLI, browser runtime, and workers do not provide native library viewing. Viewer transport requires an unrestricted workspace. To read signatures without opening a viewer on a native host, use libfunctions(alias, '-full').",
        ],
    }],
    example_exemption: Some("A mounted application viewer is required. The native FFI session fixture loads a compiled C library and verifies the acknowledged viewer document through the language binding."),
    links: &[BuiltinDocumentationLink {
        label: "MathWorks libfunctionsview reference",
        target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/libfunctionsview.html"),
    }],
    evidence: BuiltinDocumentationEvidence {
        implementation: LOAD_IMPLEMENTATION,
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::IntegrationTest,
            label: "Loaded alias and selected viewer acknowledgement",
            location: "crates/runmat-runtime/tests/native_ffi_session.rs",
        }],
        notes: &[],
    },
    introduced: Some("0.7.3"),
    status: Some(BuiltinDocumentationStatus::Stable),
    ..BuiltinDocumentation::EMPTY
};
