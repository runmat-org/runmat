use crate::*;
use runmat_types::*;

const INPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "nu",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Real single or double degrees of freedom.",
}];
const MEAN: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "m",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Mean, with the size and floating class of nu.",
};
const OUTPUTS: &[BuiltinParamDescriptor] = &[
    MEAN,
    BuiltinParamDescriptor {
        name: "v",
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Variance, with the size and floating class of nu.",
    },
];
pub const TSTAT_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "[m,v] = tstat(nu)",
            inputs: INPUTS,
            outputs: OUTPUTS,
        },
        BuiltinSignatureDescriptor {
            label: "m = tstat(nu)",
            inputs: INPUTS,
            outputs: &[MEAN],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM.TSTAT.INVALID_INPUT",
        identifier: Some("RunMat:tstat:InvalidArgument"),
        when: "nu is not real single or double, or more than two outputs are requested.",
        message: "tstat: expected real single or double nu and at most two outputs",
    }],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 1 {
        diagnostics.push(crate::catalog::inference::argument_error(
            "RM.TSTAT.ARITY",
            "expected one input",
            0,
        ));
    }
    let mut output = request
        .arguments
        .first()
        .cloned()
        .unwrap_or_else(|| ValueFact::unknown(DynamicReason::RuntimeValue));
    if !matches!(
        output.kind,
        ValueKindFact::Unknown
            | ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Single | NumericClass::Double,
                domain: NumericDomain::Real
            })
    ) {
        diagnostics.push(crate::catalog::inference::argument_error(
            "RM.TSTAT.CLASS",
            "nu must be real single or double",
            0,
        ));
    }
    output.residency = ResidencyFact::Unknown;
    let mut contract = CallContract::fixed(vec![output.clone(), output]);
    contract.effects = entry.contract.effect_set();
    let mut result = infer_call(&contract, request);
    result.diagnostics.extend(diagnostics);
    result
}

pub const TSTAT_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "tstat" },
    descriptor: &TSTAT_DESCRIPTOR,
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("tstat"), slug: Some("tstat"),
        summary: "Compute Student's t distribution mean and variance.",
        description: "`[m,v] = tstat(nu)` computes the moments independently for each degree-of-freedom value. Both outputs preserve the input size and floating class. One output returns the mean.",
        keywords: &["tstat", "student t", "mean", "variance"],
        related: &["tpdf", "tcdf", "tinv"],
        sections: &[
            BuiltinDocumentationSection { heading: "Moments", paragraphs: &["The mean is zero for nu > 1 and NaN otherwise. The variance is nu/(nu-2) for nu > 2 and NaN otherwise. Positive infinity returns mean zero and variance one: the documented variance nu/(nu-2) = 1/(1-2/nu) tends to 1 as nu grows, which is the variance of the standard normal distribution that the t distribution approaches. Nonpositive and NaN parameters return NaN for both moments.", "Inputs must be real single or double scalars or arrays. Integer, logical, complex and text inputs produce an error."] },
            BuiltinDocumentationSection {
                heading: "Execution",
                paragraphs: &[
                    "Host single and double arrays support managed finite-memory invocation: the kernel borrows input storage and fills exact retained outputs without a second input copy or scan workspace. Output claims remain live with their returned values. Host work checks cancellation and resource authority in bounded scan chunks.",
                    "Supported dense real GPU arrays compute moments on the selected input device, preserving shape, floating class, and gpuArray residency. A supported empty array receives fresh resident outputs without a kernel launch. In an unrestricted workspace that permits host fallback, an input without a native recipe uses checked host evaluation and restores the results through its original provider. A failed native computation does not retry on the host. GPU calls under finite host or device limits report InsufficientResourceEvidence before planning or transfer.",
                ],
            },
        ],
        examples: &[BuiltinExample { id: "moments", title: "Compute moments for several degrees of freedom", program: "[m,v] = tstat([1 2 3 5 Inf]);", display_output: None, compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isnan(m(1))); assert(isequal(m(2:end), [0 0 0 0])); assert(all(isnan(v(1:2)))); assert(max(abs(v(3:end)-[3 5/3 1])) < 1e-12);" } }],
        example_exemption: None, faqs: &[],
        links: &[BuiltinDocumentationLink { label: "MathWorks tstat reference", target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/stats/tstat.html") }], media: &[],
        evidence: BuiltinDocumentationEvidence { implementation: &[BuiltinDocumentationLink { label: "Runtime implementation", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/stats/summary/distributions/tstat.rs") }], verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Student-t moments and precision", location: "crates/runmat-runtime/src/builtins/stats/summary/distributions/tstat.rs" }], notes: &[] },
        introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
    },
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        ..super::TPDF_CATALOG_ENTRY.contract
    },
    extensions: &[], integer_capabilities: &[],
    integer_audit: Some(&BuiltinIntegerAuditDescriptor { kind: BuiltinIntegerAuditKind::NotApplicable, canonical_builtin: None, notes: "Only real single and double parameters are accepted; integer and logical inputs reject before payload access." }),
    ..super::TPDF_CATALOG_ENTRY
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&TSTAT_CATALOG_ENTRY];

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inference_preserves_shape_class_and_two_output_contract() {
        let input = ValueFact::proven(
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Single,
                domain: NumericDomain::Real,
            }),
            ShapeFact::from(vec![Some(2), Some(3)]),
            StorageFact::Dense,
        );
        let mut request = CallRequest {
            arguments: vec![input.clone()],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(2)),
        };
        let result = infer(&request, &TSTAT_CATALOG_ENTRY);
        assert!(result.diagnostics.is_empty());
        for output in result.outputs {
            assert_eq!(output.kind, input.kind);
            assert_eq!(output.shape, input.shape);
        }
        request.outputs = OutputSelection::new(RequestedOutputCount::Exactly(1));
        let mean = infer(&request, &TSTAT_CATALOG_ENTRY);
        assert!(mean.diagnostics.is_empty());
        assert_eq!(mean.outputs.len(), 1);
        assert_eq!(mean.outputs[0].kind, input.kind);
        assert_eq!(mean.outputs[0].shape, input.shape);
        request.outputs = OutputSelection::new(RequestedOutputCount::Exactly(3));
        assert!(!infer(&request, &TSTAT_CATALOG_ENTRY).diagnostics.is_empty());
        request.arguments[0].kind = ValueKindFact::Logical;
        assert!(!infer(&request, &TSTAT_CATALOG_ENTRY).diagnostics.is_empty());
    }
}
