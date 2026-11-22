use crate::*;

const LEFT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "lhs",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Scalar pattern, string scalar, or character row vector.",
};
const RIGHT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "rhs",
    ..LEFT
};

pub const PATTERN_OR_ERROR_INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.PATTERN.OR.INVALID_INPUT",
    identifier: Some("RunMat:pattern.or:InvalidInput"),
    when: "An operand is not scalar text or a scalar pattern, or neither operand is a pattern.",
    message: "pattern.or: expected scalar pattern or text operands with at least one pattern",
};
pub const PATTERN_OR_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.PATTERN.OR.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:pattern.or:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "pattern.or: too many output arguments",
};

pub const PATTERN_OR_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "pat = lhs | rhs",
        inputs: &[LEFT, RIGHT],
        outputs: &[BuiltinParamDescriptor {
            name: "pat",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Pattern matching either operand, left first.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[
        PATTERN_OR_ERROR_INVALID_INPUT,
        PATTERN_OR_ERROR_TOO_MANY_OUTPUTS,
    ],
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

pub const PATTERN_OR_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "pattern.or" },
    descriptor: &PATTERN_OR_DESCRIPTOR,
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("Match either pattern"),
        slug: Some("pattern-or"),
        summary: "Use `|` to match one of two patterns.",
        description: "Alternatives are tried from left to right. At least one operand must be a scalar pattern. A string scalar or character row vector in the other operand matches its literal text.",
        keywords: &["pattern", "alternation", "literal match"],
        related: &["pattern", "matches", "clip"],
        sections: &[BuiltinDocumentationSection {
            heading: "Finite-memory selection",
            paragraphs: &["Whole table-variable names can be matched against nonempty literal alternatives in finite-memory sessions. General regular expressions and their search operations require an ordinary session."],
        }],
        examples: &[BuiltinExample {
            id: "match-either-word",
            title: "Match either of two complete words",
            program: "pat = pattern(\"alpha\") | \"beta\";\ntf = matches([\"alpha\", \"beta\", \"alphabet\"], pat);",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(isequal(tf, [true, true, false]));",
            },
        }],
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        ..super::PATTERN_CATALOG_ENTRY.contract
    },
    integer_audit: Some(&BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes: "Pattern alternatives take host text or pattern operands, not numeric data.",
    }),
    ..super::PATTERN_CATALOG_ENTRY
};
