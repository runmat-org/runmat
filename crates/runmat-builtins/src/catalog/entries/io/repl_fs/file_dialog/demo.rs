use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{CallInference, CallRequest, EffectKind};

const PRODUCT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "type",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Product family: matlab, simulink, toolbox, or blockset.",
};
const SHORT_NAME: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "name",
    description:
        "The product short name, such as stats for Statistics and Machine Learning Toolbox.",
    ..PRODUCT
};

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "demo",
            inputs: &[],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "demo(type)",
            inputs: &[PRODUCT],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "demo(type, name)",
            inputs: &[PRODUCT, SHORT_NAME],
            outputs: &[],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.DEMO.ARGUMENT",
            identifier: Some("RunMat:demo:InvalidArgument"),
            when: "An input, argument count, or requested output is invalid.",
            message: "invalid demo arguments",
        },
        BuiltinErrorDescriptor {
            code: "RM.DEMO.DESTINATION",
            identifier: Some("RunMat:demo:ExamplesUnavailable"),
            when: "The product selection has no configured examples page.",
            message: "no examples destination",
        },
        BuiltinErrorDescriptor {
            code: "RM.DEMO.NO_BROWSER",
            identifier: Some("RunMat:demo:BrowserUnavailable"),
            when: "The selected host has no external browser launcher.",
            message: "browser unavailable",
        },
        BuiltinErrorDescriptor {
            code: "RM.DEMO.LAUNCH",
            identifier: Some("RunMat:demo:BrowserLaunchFailed"),
            when: "The selected launcher refused or could not confirm submission.",
            message: "browser launch failed",
        },
    ],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() > 2 {
        diagnostics.push(argument_error(
            "RM-CATALOG-DEMO-ARITY",
            "demo accepts up to two inputs",
            2,
        ));
    }
    for (index, argument) in request.arguments.iter().take(2).enumerate() {
        if !super::text(argument) {
            diagnostics.push(argument_error(
                "RM-CATALOG-DEMO-TEXT",
                "demo arguments must be character vectors or string scalars",
                index,
            ));
        }
    }
    finish_fixed_outputs(entry, request, Vec::new(), diagnostics)
}

pub(super) const ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "demo" },
    descriptor: &DESCRIPTOR,
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("demo"),
        slug: Some("demo"),
        summary: "Open examples in your browser.",
        description: "Run `demo` to open the featured RunMat examples. To open examples for a specific product, enter `demo matlab` or `demo toolbox stats`.",
        keywords: &["examples", "demos", "browser"],
        related: &["web"],
        sections: &[BuiltinDocumentationSection {
            heading: "Choose a product",
            paragraphs: &[
                "`demo matlab` and `demo simulink` open the corresponding R2026a examples. Named product routes include `demo toolbox stats`, `demo toolbox vision`, `demo simulink slcontrol`, and `demo blockset mcb`.",
                "You can also use function syntax, such as `demo(\"toolbox\", \"stats\")`. The command returns no value.",
                "The selected session needs an external browser launcher. An unsupported product or unavailable launcher produces an error.",
            ],
        }],
        example_exemption: Some("Running the command opens a page on the selected desktop. The dispatch fixture uses a recording browser host."),
        links: &[BuiltinDocumentationLink {
            label: "MathWorks R2026a demo reference",
            target: BuiltinDocumentationLinkTarget::External("https://jp.mathworks.com/help/matlab/ref/demo.html"),
        }],
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        effects: &[EffectKind::UserInterface, EffectKind::HostCallback, EffectKind::MaySuspend, EffectKind::MayThrow],
        ..super::web::ENTRY.contract
    },
    integer_audit: Some(&BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes: "The browser destination is selected only from text arguments.",
    }),
    ..super::web::ENTRY
};
