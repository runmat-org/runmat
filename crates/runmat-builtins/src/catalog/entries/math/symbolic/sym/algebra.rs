use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{CallInference, CallRequest, DynamicReason, ValueFact, ValueKindFact};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let inputs = entry.descriptor.signatures[0].inputs;
    let required = inputs
        .iter()
        .filter(|p| matches!(p.arity, BuiltinParamArity::Required))
        .count();
    if !(required..=inputs.len()).contains(&request.arguments.len()) {
        diagnostics.push(argument_error(
            "RM-SYMBOLIC-ARITY",
            "Unexpected number of symbolic arguments",
            0,
        ));
    }
    let mut result = ValueFact::unknown(DynamicReason::RuntimeValue);
    result.kind = ValueKindFact::Symbolic;
    if entry.identity.name != "subs" {
        if let Some(x) = request.arguments.first() {
            result.shape = x.shape.clone();
        }
    }
    finish_fixed_outputs(entry, request, vec![result], diagnostics)
}
const X: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "expr",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Symbolic scalar or array.",
};
const Y: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "y",
    description: "Symbolic result.",
    ..X
};
const OPTIONAL: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "vars",
    arity: BuiltinParamArity::Optional,
    description: "Variables to collect.",
    ..X
};
const SOURCE:&str="https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/symbolic/sym/algebra.rs";
macro_rules! operation {
    ($id:ident,$name:literal,$signature:literal,$args:expr,$summary:literal,$detail:literal,$example:literal,$check:literal) => {
        pub(super) const $id: BuiltinCatalogEntry = BuiltinCatalogEntry {
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            identity: BuiltinCatalogIdentity { name: $name },
            descriptor: &BuiltinDescriptor {
                signatures: &[BuiltinSignatureDescriptor {
                    label: $signature,
                    inputs: $args,
                    outputs: &[Y],
                }],
                output_mode: BuiltinOutputMode::Fixed,
                completion_policy: BuiltinCompletionPolicy::Public,
                errors: &[BuiltinErrorDescriptor {
                    code: "RM.SYMBOLIC.INVALID_ARGUMENT",
                    identifier: Some(concat!("RunMat:", $name, ":InvalidArgument")),
                    when: "Unsupported form or expression size.",
                    message: "Check symbolic inputs and expression size.",
                }],
            },
            contract: BuiltinContractDeclaration {
                maturity: BuiltinContractMaturity::Incomplete,
                inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
                ..super::SYM_CATALOG_ENTRY.contract
            },
            documentation: BuiltinDocumentation {
                authority: BuiltinDocumentationAuthority::Catalog,
                title: Some($name),
                slug: Some($name),
                summary: $summary,
                description: $detail,
                keywords: &[$name, "symbolic"],
                related: &["sym", "simplify"],
                sections: &[BuiltinDocumentationSection {
                    heading: "Inputs",
                    paragraphs: &[$detail],
                }],
                examples: &[BuiltinExample {
                    id: "polynomial",
                    title: $summary,
                    program: $example,
                    display_output: None,
                    compatibility: BuiltinExampleCompatibility::Matlab,
                    harness: BuiltinExampleHarness::Portable,
                    fixture: BuiltinExampleFixture::None,
                    requirements: BuiltinExampleRequirements::NONE,
                    verification: BuiltinExampleVerification::Assertions { source: $check },
                }],
                example_exemption: None,
                faqs: &[],
                links: &[],
                media: &[],
                evidence: BuiltinDocumentationEvidence {
                    implementation: &[BuiltinDocumentationLink {
                        label: "Symbolic algebra",
                        target: BuiltinDocumentationLinkTarget::Source(SOURCE),
                    }],
                    verification: &[BuiltinEvidenceReference {
                        kind: BuiltinEvidenceKind::UnitTest,
                        label: "Symbolic operations",
                        location: "crates/runmat-runtime/src/builtins/math/symbolic/sym.rs",
                    }],
                    notes: &[],
                },
                introduced: None,
                status: Some(BuiltinDocumentationStatus::Stable),
            },
            integer_capabilities: &[],
            ..super::SYM_CATALOG_ENTRY
        };
    };
}
operation!(SUBS,"subs","y = subs(expr, replacement) or subs(expr, vars, replacement)",&[X,BuiltinParamDescriptor{name:"arg",description:"Replacement or variables to replace.",..X},BuiltinParamDescriptor{name:"replacement",description:"Values to substitute.",..OPTIONAL}],"Replace symbolic variables.","Provide one replacement for the default variable or supply variables and matching values. Multiple substitutions take effect simultaneously.","x = sym('x'); y = subs(x^2,x,3)","assert(double(y)==9)");
operation!(COLLECT,"collect","y = collect(expr, vars)",&[X,OPTIONAL],"Group polynomial coefficients.","Specify variables to group the terms by their powers. Other symbols remain in the coefficients.","x = sym('x'); y = collect(x + x^2 + 2*x,x)","assert(double(subs(y,x,2))==10)");
operation!(EXPAND,"expand","y = expand(expr)",&[X],"Expand products of polynomials.","Distribute products and positive integer powers through sums. Large expansions can exceed the computation limit.","x = sym('x'); y = expand((x+1)^2)","assert(double(subs(y,x,2))==9)");
