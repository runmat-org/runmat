use crate::*;

const INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "lhs",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Scalar host pattern, string scalar, or character row vector.",
};
const RHS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "rhs",
    ..INPUT
};

pub const PATTERN_PLUS_ERROR_INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.PATTERN.PLUS.INVALID_INPUT",
    identifier: Some("RunMat:pattern.plus:InvalidInput"),
    when: "An operand is not a scalar pattern or text, neither operand is a pattern, or a combined repetition count overflows.",
    message: "pattern.plus: expected scalar pattern or text operands with at least one pattern",
};

pub const PATTERN_PLUS_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.PATTERN.PLUS.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:pattern.plus:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "pattern.plus: too many output arguments",
};

pub const PATTERN_PLUS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "pat = lhs + rhs",
        inputs: &[INPUT, RHS],
        outputs: &[BuiltinParamDescriptor {
            name: "pat",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Pattern matching the two operands in order.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[
        PATTERN_PLUS_ERROR_INVALID_INPUT,
        PATTERN_PLUS_ERROR_TOO_MANY_OUTPUTS,
    ],
};

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("Concatenate patterns"),
    slug: Some("pattern-plus"),
    summary: "Match two pattern or text operands in order.",
    description: "At least one operand must be a scalar pattern. A string scalar or character row vector matches literally.",
    keywords: &["pattern", "concatenate", "strings"],
    related: &["pattern", "digitsPattern", "matches", "clip"],
    sections: &[BuiltinDocumentationSection {
        heading: "Placement and limits",
        paragraphs: &["Finite-memory sessions support literal concatenation and a single contiguous decimal run from `digitsPattern` with optional literal text before and after it. Whole table-variable names use this representation directly. Regex-based consumers and general regular-expression composition require an ordinary session."],
    }],
    examples: &[BuiltinExample {
        id: "numbered-variable-name",
        title: "Match a numbered variable name",
        program: "p = \"Var\" + digitsPattern(1); tf = matches(\"Var2\", p)",
        display_output: Some("tf = logical 1"),
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(tf); assert(matches(\"Var٢\", p)); assert(~matches(\"Var12\", p));",
        },
    }],
    evidence: BuiltinDocumentationEvidence {
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Compiled Unicode pattern and clip selector",
            location: "runmat-vm/tests/integer_pattern_and_string_transform_semantics.rs::compiled_pattern_concatenation_selects_clip_variables",
        }],
        ..BuiltinDocumentationEvidence::EMPTY
    },
    status: Some(BuiltinDocumentationStatus::Partial),
    ..BuiltinDocumentation::EMPTY
};

fn infer(
    request: &runmat_types::CallRequest,
    entry: &BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    crate::catalog::inference::finish_fixed(
        entry,
        request,
        super::facts::composed_pattern_fact(),
        Vec::new(),
    )
}

pub const PATTERN_PLUS_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "pattern.plus" },
    descriptor: &PATTERN_PLUS_DESCRIPTOR,
    documentation: DOCUMENTATION,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        ..super::PATTERN_CATALOG_ENTRY.contract
    },
    integer_audit: Some(&BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes: "Operands must be patterns or host text. The Pattern overload never performs numeric addition or implicit numeric conversion.",
    }),
    ..super::PATTERN_CATALOG_ENTRY
};
