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
        description: "Run `demo` to open the featured RunMat examples in your browser.",
        keywords: &["examples", "demos", "browser"],
        related: &["web"],
        sections: &[BuiltinDocumentationSection {
            heading: "Choose a product",
            paragraphs: &[
                "`demo matlab` and `demo simulink` open the R2026a examples for those products. For any other product, pass its family and its documentation short name: `demo toolbox stats` opens the Statistics and Machine Learning Toolbox examples, `demo toolbox vision` the Computer Vision Toolbox examples, `demo simulink slcontrol` the Simulink Control Design examples and `demo blockset mcb` the Motor Control Blockset examples.",
                "The short name selects the page at `https://www.mathworks.com/help/releases/R2026a/<name>/examples.html`. A short name is lowercase letters, digits and underscores; full product names such as `Statistics and Machine Learning Toolbox` are rejected with `RunMat:demo:ExamplesUnavailable`, as in R2024b and later. In function syntax, pass string scalars or character vectors, for example `demo(\"toolbox\", \"stats\")`. `demo` takes no third argument and returns no value.",
                "Run `demo` in a session with an external browser launcher. RunMat reports an error if the selected destination is unsupported or the browser cannot open it.",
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
