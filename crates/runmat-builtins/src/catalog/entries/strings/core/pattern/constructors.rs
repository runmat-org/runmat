use crate::*;
use runmat_types::{ResidencyFact, ValueKindFact};
const INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "characters",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Character vector or string scalar.",
};
const OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "pat",
    description: "Host pattern.",
    ..INPUT
}];
fn infer(
    request: &runmat_types::CallRequest,
    entry: &BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    use crate::catalog::inference::{argument_error, finish_fixed};
    let name = entry.identity.name;
    let case = name == "caseInsensitivePattern";
    let mut errors = Vec::new();
    if request.arguments.is_empty() || request.arguments.len() > if case { 1 } else { 2 } {
        errors.push(argument_error(
            format!("RM-CATALOG-{name}-ARITY"),
            format!("Invalid input count for {name}"),
            0,
        ));
    }
    for (i, arg) in request.arguments.iter().enumerate() {
        let valid = match &arg.kind {
            ValueKindFact::String => arg.shape.element_count().is_none_or(|n| n == 1),
            ValueKindFact::Character => {
                if request.arguments.len() == 2 {
                    arg.shape.element_count().is_none_or(|n| n == 1)
                } else {
                    arg.shape
                        .known_dims()
                        .and_then(|dims| dims.first().copied().flatten())
                        .is_none_or(|n| n <= 1)
                }
            }
            ValueKindFact::Object(obj) if case => obj
                .runtime_class
                .as_ref()
                .is_none_or(|class| class == &runmat_types::standard::PATTERN.owned()),
            ValueKindFact::Unknown => true,
            _ => false,
        };
        if !valid || matches!(arg.residency, ResidencyFact::Device { .. }) {
            errors.push(argument_error(
                format!("RM-CATALOG-{name}-INPUT"),
                format!("Invalid operand for {name}"),
                i,
            ));
        }
    }
    finish_fixed(entry, request, super::facts::pattern_fact(), errors)
}
pub const CHARACTER_LIST_PATTERN_ERROR_INVALID_INPUT: BuiltinErrorDescriptor =
    BuiltinErrorDescriptor {
        code: "RM.CHARACTER_LIST_PATTERN.INVALID_INPUT",
        identifier: Some("RunMat:characterListPattern:InvalidInput"),
        when: "The input does not match a supported form.",
        message: "characterListPattern: invalid input",
    };
pub const CHARACTER_LIST_PATTERN_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor =
    BuiltinErrorDescriptor {
        code: "RM.CHARACTER_LIST_PATTERN.TOO_MANY_OUTPUTS",
        identifier: Some("RunMat:characterListPattern:TooManyOutputs"),
        when: "More than one output is requested.",
        message: "characterListPattern: too many output arguments",
    };
pub const CHARACTER_LIST_PATTERN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "pat = characterListPattern(characters)",
            inputs: &[INPUT],
            outputs: OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "pat = characterListPattern(startCharacter,endCharacter)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "startCharacter",
                    description: "First character in the range.",
                    ..INPUT
                },
                BuiltinParamDescriptor {
                    name: "endCharacter",
                    description: "Last character in the range.",
                    ..INPUT
                },
            ],
            outputs: OUTPUT,
        },
    ],
    errors: &[
        CHARACTER_LIST_PATTERN_ERROR_INVALID_INPUT,
        CHARACTER_LIST_PATTERN_ERROR_TOO_MANY_OUTPUTS,
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};
pub const CHARACTER_LIST_PATTERN_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "characterListPattern"
    },
    descriptor: &CHARACTER_LIST_PATTERN_DESCRIPTOR,
    documentation: BuiltinDocumentation {
        title: Some("characterListPattern"),
        slug: Some("characterListPattern"),
        summary: "Match one character from a list or an inclusive character range.",
        description: "Match one character from a list or an inclusive character range.",
        keywords: &[
            "characterListPattern",
            "pattern"
        ],
        related: &[
            "pattern"
        ],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Matching",
                paragraphs: &[
                    "A single argument lists literal characters, including punctuation. For a range, supply two characters in ascending UTF-16 order."
                ]
            }
        ],
        examples: &[
            BuiltinExample {
                id: "character-list-pattern",
                title: "Match a text scalar",
                program: r#"tf = matches("c", characterListPattern("a","d"))"#,
                display_output: None,
                compatibility: BuiltinExampleCompatibility::RunMat,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(tf)"
                }
            }
        ],
        authority: BuiltinDocumentationAuthority::Catalog,
        example_exemption: None,
        faqs: &[
        ],
        links: &[
        ],
        media: &[
        ],
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
        evidence: BuiltinDocumentationEvidence {
            implementation: &[
                BuiltinDocumentationLink {
                    label: "Implementation",
                    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/strings/core/pattern.rs")
                }
            ],
            verification: &[
                BuiltinEvidenceReference {
                    kind: BuiltinEvidenceKind::UnitTest,
                    label: "Pattern composition",
                    location: "builtins::strings::core::pattern::tests::regexp_pattern_options_preserve_scoped_composition_and_dot_default"
                }
            ],
            notes: &[
            ]
        }
    },
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        ..super::PATTERN_CATALOG_ENTRY.contract
    },
    integer_audit: Some(&BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes: "Numeric inputs have no implicit text conversion."
    }),
    ..super::PATTERN_CATALOG_ENTRY
};
pub const CASE_INSENSITIVE_PATTERN_ERROR_INVALID_INPUT: BuiltinErrorDescriptor =
    BuiltinErrorDescriptor {
        code: "RM.CASE_INSENSITIVE_PATTERN.INVALID_INPUT",
        identifier: Some("RunMat:caseInsensitivePattern:InvalidInput"),
        when: "The input does not match a supported form.",
        message: "caseInsensitivePattern: invalid input",
    };
pub const CASE_INSENSITIVE_PATTERN_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor =
    BuiltinErrorDescriptor {
        code: "RM.CASE_INSENSITIVE_PATTERN.TOO_MANY_OUTPUTS",
        identifier: Some("RunMat:caseInsensitivePattern:TooManyOutputs"),
        when: "More than one output is requested.",
        message: "caseInsensitivePattern: too many output arguments",
    };
pub const CASE_INSENSITIVE_PATTERN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "newpat = caseInsensitivePattern(pat)",
        inputs: &[BuiltinParamDescriptor {
            name: "pat",
            description: "Scalar pattern or literal text.",
            ..INPUT
        }],
        outputs: OUTPUT,
    }],
    errors: &[
        CASE_INSENSITIVE_PATTERN_ERROR_INVALID_INPUT,
        CASE_INSENSITIVE_PATTERN_ERROR_TOO_MANY_OUTPUTS,
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};
pub const CASE_INSENSITIVE_PATTERN_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "caseInsensitivePattern"
    },
    descriptor: &CASE_INSENSITIVE_PATTERN_DESCRIPTOR,
    documentation: BuiltinDocumentation {
        title: Some("caseInsensitivePattern"),
        slug: Some("caseInsensitivePattern"),
        summary: "Ignore case inside a pattern or a literal text scalar.",
        description: "Ignore case inside a pattern or a literal text scalar.",
        keywords: &[
            "caseInsensitivePattern",
            "pattern"
        ],
        related: &[
            "pattern"
        ],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Matching",
                paragraphs: &[
                    "The following pattern keeps its own case rules when you join patterns with +."
                ]
            }
        ],
        examples: &[
            BuiltinExample {
                id: "case-insensitive-pattern",
                title: "Match a text scalar",
                program: r#"tf = matches("AbC", caseInsensitivePattern("abc"))"#,
                display_output: None,
                compatibility: BuiltinExampleCompatibility::RunMat,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(tf)"
                }
            }
        ],
        authority: BuiltinDocumentationAuthority::Catalog,
        example_exemption: None,
        faqs: &[
        ],
        links: &[
        ],
        media: &[
        ],
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
        evidence: BuiltinDocumentationEvidence {
            implementation: &[
                BuiltinDocumentationLink {
                    label: "Implementation",
                    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/strings/core/pattern.rs")
                }
            ],
            verification: &[
                BuiltinEvidenceReference {
                    kind: BuiltinEvidenceKind::UnitTest,
                    label: "Pattern composition",
                    location: "builtins::strings::core::pattern::tests::regexp_pattern_options_preserve_scoped_composition_and_dot_default"
                }
            ],
            notes: &[
            ]
        }
    },
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        ..super::PATTERN_CATALOG_ENTRY.contract
    },
    integer_audit: Some(&BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes: "Numeric inputs have no implicit text conversion."
    }),
    ..super::PATTERN_CATALOG_ENTRY
};
