use crate::catalog::inference::{argument_error, finish_fixed, known_invalid_text_scalar};
use crate::*;
use runmat_types::{
    broadcast_shape, CallInference, CallRequest, NumericClass, NumericDomain, NumericFact,
    ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

const fn param(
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

const A: BuiltinParamDescriptor =
    param("A", BuiltinParamType::NumericArray, "First numeric array.");
const B: BuiltinParamDescriptor = param(
    "B",
    BuiltinParamType::NumericArray,
    "Second numeric array, with a size compatible with A.",
);
const LEVEL: BuiltinParamDescriptor = param(
    "tol",
    BuiltinParamType::StringScalar,
    "Tolerance level: verytight, tight, loose, or veryloose.",
);
const OPTION: BuiltinParamDescriptor = param(
    "Name",
    BuiltinParamType::PropertyName,
    "AbsoluteTolerance or RelativeTolerance.",
);
const TOLERANCE: BuiltinParamDescriptor = param(
    "Value",
    BuiltinParamType::NumericScalar,
    "Real single or double tolerance.",
);
const TF: BuiltinParamDescriptor = param(
    "TF",
    BuiltinParamType::LogicalArray,
    "Approximate equality at each element of the expanded shape.",
);

pub const ISAPPROX_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.ISAPPROX.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:isapprox:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "isapprox: too many output arguments",
};
const INVALID: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.ISAPPROX.INVALID_ARGUMENT",
    identifier: Some("RunMat:isapprox:InvalidArgument"),
    when: "The call has invalid operands, dimensions, or tolerance options.",
    message: "isapprox: invalid argument",
};
pub const ISAPPROX_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "TF = isapprox(A, B)",
            inputs: &[A, B],
            outputs: &[TF],
        },
        BuiltinSignatureDescriptor {
            label: "TF = isapprox(A, B, tol)",
            inputs: &[A, B, LEVEL],
            outputs: &[TF],
        },
        BuiltinSignatureDescriptor {
            label: "TF = isapprox(A, B, Name=Value)",
            inputs: &[A, B, OPTION, TOLERANCE],
            outputs: &[TF],
        },
        BuiltinSignatureDescriptor {
            label: "TF = isapprox(A, B, Name1=Value1, Name2=Value2)",
            inputs: &[A, B, OPTION, TOLERANCE, OPTION, TOLERANCE],
            outputs: &[TF],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[INVALID, ISAPPROX_ERROR],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if !matches!(request.arguments.len(), 2..=4 | 6) {
        diagnostics.push(argument_error(
            "RM.CATALOG.ISAPPROX.ARITY",
            "expected two arrays and a tolerance level or tolerance name-value pairs",
            0,
        ));
    }
    for (index, operand) in request.arguments.iter().take(2).enumerate() {
        if !matches!(
            operand.kind,
            ValueKindFact::Numeric(_) | ValueKindFact::Unknown
        ) || known_resident(operand)
        {
            diagnostics.push(argument_error(
                "RM.CATALOG.ISAPPROX.NUMERIC",
                "expected a host numeric array",
                index,
            ));
        }
    }
    let text_controls = match request.arguments.len() {
        3 | 4 => &[2][..],
        6 => &[2, 4][..],
        _ => &[],
    };
    for &index in text_controls {
        let control = &request.arguments[index];
        if !matches!(
            control.kind,
            ValueKindFact::Unknown | ValueKindFact::String | ValueKindFact::Character
        ) || known_resident(control)
            || known_invalid_text_scalar(control)
        {
            diagnostics.push(argument_error(
                "RM.CATALOG.ISAPPROX.OPTION_TEXT",
                "expected a host string scalar or character row for the tolerance level or option name",
                index,
            ));
        }
    }
    if matches!(request.arguments.len(), 4 | 6) {
        for index in (3..request.arguments.len()).step_by(2) {
            let control = &request.arguments[index];
            if !matches!(
                control.kind,
                ValueKindFact::Unknown
                    | ValueKindFact::Numeric(NumericFact {
                        class: NumericClass::Double | NumericClass::Single,
                        domain: NumericDomain::Real,
                    })
            ) || known_resident(control)
                || control
                    .shape
                    .element_count()
                    .is_some_and(|count| count != 1)
            {
                diagnostics.push(argument_error(
                    "RM.CATALOG.ISAPPROX.OPTION_VALUE",
                    "expected a real single or double host scalar tolerance",
                    index,
                ));
            }
        }
    }
    let shape = if let [a, b, ..] = request.arguments.as_slice() {
        match broadcast_shape(&a.shape, &b.shape) {
            Ok(shape) => shape,
            Err(diagnostic) => {
                diagnostics.push(diagnostic);
                ShapeFact::Unknown
            }
        }
    } else {
        ShapeFact::Unknown
    };
    let storage = match shape.element_count() {
        Some(1) => StorageFact::Scalar,
        Some(_) => StorageFact::Dense,
        None => StorageFact::Unknown,
    };
    finish_fixed(
        entry,
        request,
        ValueFact::proven(ValueKindFact::Logical, shape, storage),
        diagnostics,
    )
}

fn known_resident(value: &ValueFact) -> bool {
    matches!(
        value.residency,
        ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
    )
}

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("isapprox"),
    slug: Some("isapprox"),
    summary: "Compare numeric arrays within an absolute or relative tolerance.",
    description: "Use `isapprox(A, B)` to compare corresponding elements when rounding or measurement error makes exact equality too strict. Compatible dimensions expand to a common size. The result is a logical array of that size.",
    keywords: &["approximate equality", "tolerance", "implicit expansion"],
    related: &["eq", "isequal", "ismembertol"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Tolerance levels",
            paragraphs: &[
                "Use `isapprox(A, B, tol)` to set both tolerances. Choose `verytight` (the default), `tight`, `loose`, or `veryloose`. In that order, the tolerances are `1e-15`, `1e-12`, `1e-8`, and `1e-3`. If either input is single precision, they are `5e-7`, `1e-6`, `1e-4`, and `1e-2`.",
                "To set them independently, pass `AbsoluteTolerance` and/or `RelativeTolerance` instead of a level. Absolute tolerance is nonnegative; relative tolerance is at least zero and less than one. If you pass just one option, the other tolerance is zero.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Comparison and input types",
            paragraphs: &[
                "For finite values, a pair matches when `abs(A-B) <= max(absoluteTolerance, relativeTolerance * max(abs(A), abs(B)))`. The relative term uses the larger magnitude, so swapping inputs leaves the result unchanged. A pair containing NaN never matches, as in the reference example where `isapprox(NaN, NaN, AbsoluteTolerance=0.02)` is false. Infinite values match only an equal infinity: `isapprox(Inf, Inf)` is true, and `isapprox(Inf, -Inf)` and `isapprox(Inf, realmax)` are false. Complex values compare by the modulus of their difference.",
                "Inputs can be single, double, or fixed-width integers. Complex inputs must be single or double. Sparse numeric inputs use their stored values and implicit zeros, including during implicit expansion. The result is always a full logical array, of the implicitly expanded size of `A` and `B`. Empty inputs give an empty logical result of the expanded size.",
                "RunMat compares host arrays on native and browser targets. MathWorks added GPU and distributed isapprox support in R2026b; those forms are outside this R2026a compatibility target.",
            ],
        },
    ],
    examples: &[BuiltinExample {
        id: "instrument-tolerance",
        title: "Compare measurements using a fixed tolerance",
        program: "measured = [20.01, 20.04, 20.8];\ntf = isapprox(measured, 20, AbsoluteTolerance=0.05)",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(tf, [true, true, false]));" },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MATLAB reference",
        target: BuiltinDocumentationLinkTarget::External(
            "https://www.mathworks.com/help/matlab/ref/isapprox.html",
        ),
    }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::IntegrationTest,
            label: "Compiled tolerance options, typed sparse values, implicit zeros, NaNs and expansion",
            location: "crates/runmat-vm/tests/functions.rs",
        }],
        notes: &["Reviewed against the MathWorks isapprox reference (www.mathworks.com/help/matlab/ref/isapprox.html): the three call forms, the four tolerance levels and their single-precision values, RelativeTolerance in [0,1), nonnegative AbsoluteTolerance, the one-option-sets-the-other-to-zero rule, the tol/name-value exclusion, the complex-requires-floating rule and the region-of-approximate-equality formula. The page does not state infinity, empty or sparse-result rules; RunMat matches equal infinities only and returns full logical results. GPU and distributed inputs were added in R2026b and are outside the R2026a target."],
    },
    introduced: Some("0.7.3"),
    status: Some(BuiltinDocumentationStatus::Stable),
};

pub const ISAPPROX_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "isapprox" },
    category: "logical/rel",
    documentation: DOCUMENTATION,
    descriptor: &ISAPPROX_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Complete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspendLocally,
        purity: BuiltinPurity::Pure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            runmat_types::EffectKind::MaySuspend,
            runmat_types::EffectKind::MayThrow,
        ],
        capabilities: &[],
    },
    placement: BuiltinPlacementContract {
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::Host,
        distributed: BuiltinDistributedPolicy::Unsupported,
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        fusion: BuiltinFusionPolicy::Boundary,
    },
    link: BuiltinLinkContract {
        reachability: BuiltinReachability::Always,
        policy: BuiltinLinkPolicy::PortableRuntime,
        execution_stack: runmat_types::ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[BuiltinIntegerCapabilityDescriptor {
        form: "TF = isapprox(A, B, ...)",
        inputs: &[BuiltinIntegerInputCapability {
            name: "A, B",
            classes: &ALL_INTEGER_CLASSES,
            availability: BuiltinIntegerInputAvailability::Documented,
            scalar_double: BuiltinIntegerScalarDoubleRule::Allowed,
            notes: "Wide integers preserve exact differences against other integral values.",
        }],
        computation_domain: BuiltinIntegerComputationDomain::Predicate,
        output_class: BuiltinIntegerOutputClassRule::Logical,
        overflow: BuiltinIntegerOverflowRule::NotApplicable,
        backend: BuiltinIntegerBackendRule::HostOnly,
        overload: BuiltinIntegerOverloadKind::BroadcastCompatible,
        notes: "Complex input is limited to single and double.",
    }],
    integer_audit: None,
    suppress_auto_output: false,
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&ISAPPROX_CATALOG_ENTRY];

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_types::{LiteralContext, OutputSelection};

    #[test]
    fn isapprox_catalog_checks_host_controls_and_preserves_broadcast() {
        let kind = |class| {
            ValueKindFact::Numeric(NumericFact {
                class,
                domain: NumericDomain::Real,
            })
        };
        let column = ValueFact::proven(
            kind(NumericClass::UInt64),
            ShapeFact::from(vec![Some(3), Some(1)]),
            StorageFact::Dense,
        );
        let row = ValueFact::proven(
            kind(NumericClass::Double),
            ShapeFact::from(vec![Some(1), Some(4)]),
            StorageFact::Dense,
        );
        let name = ValueFact::scalar(ValueKindFact::String);
        let value = ValueFact::scalar(kind(NumericClass::Single));
        let call = |arguments| {
            infer(
                &CallRequest {
                    arguments,
                    literals: LiteralContext::default(),
                    outputs: OutputSelection::default(),
                },
                &ISAPPROX_CATALOG_ENTRY,
            )
        };

        let valid = call(vec![
            column.clone(),
            row.clone(),
            name.clone(),
            value.clone(),
        ]);
        assert!(valid.diagnostics.is_empty());
        assert_eq!(valid.outputs[0].kind, ValueKindFact::Logical);
        assert_eq!(
            valid.outputs[0].shape,
            ShapeFact::from(vec![Some(3), Some(4)])
        );

        let mut device = row.clone();
        device.residency = ResidencyFact::Device { provider: None };
        let mut remote = value.clone();
        remote.residency = ResidencyFact::Remote { pool: None };
        let invalid = call(vec![column.clone(), device, name.clone(), remote]);
        assert_eq!(invalid.diagnostics.len(), 2);
        assert_eq!(
            call(vec![column.clone(), row.clone(), value])
                .diagnostics
                .len(),
            1
        );
        assert_eq!(
            call(vec![
                column.clone(),
                row.clone(),
                name,
                ValueFact::scalar(kind(NumericClass::UInt64))
            ])
            .diagnostics
            .len(),
            1
        );
        assert!(
            call(vec![column, row, ValueFact::scalar(ValueKindFact::Unknown)])
                .diagnostics
                .is_empty()
        );
    }
}
