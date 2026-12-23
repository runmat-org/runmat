use super::*;

pub const RATIO_SENTIMENT_SCORES_ERROR_INVALID_INPUT: BuiltinErrorDescriptor =
    BuiltinErrorDescriptor {
        code: "RM.RATIO_SENTIMENT_SCORES.INVALID_INPUT",
        identifier: Some("RunMat:ratioSentimentScores:InvalidInput"),
        when: "The documents, name-value options, or output count are invalid.",
        message: "ratioSentimentScores: invalid input",
    };

const DOCUMENTS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "documents",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A tokenizedDocument array.",
};
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "NameValue",
    ty: BuiltinParamType::NameValuePairs,
    arity: BuiltinParamArity::Variadic,
    description: "Optional Threshold and SentimentLexicon.",
    ..DOCUMENTS
};
const COMPOUND: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "compoundScores",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Column vector of positive (1), neutral (0), or negative (-1) classifications.",
};
const POSITIVE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "positiveScores",
    description: "Sum of the positive lexical scores in each document.",
    ..COMPOUND
};
const NEGATIVE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "negativeScores",
    description: "Sum of the negative lexical scores in each document.",
    ..COMPOUND
};
pub(super) const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "scores = ratioSentimentScores(documents)",
            inputs: &[DOCUMENTS],
            outputs: &[COMPOUND],
        },
        BuiltinSignatureDescriptor {
            label: "scores = ratioSentimentScores(documents, Name, Value)",
            inputs: &[DOCUMENTS, OPTIONS],
            outputs: &[COMPOUND],
        },
        BuiltinSignatureDescriptor {
            label: "[scores, positive, negative] = ratioSentimentScores(documents)",
            inputs: &[DOCUMENTS],
            outputs: &[COMPOUND, POSITIVE, NEGATIVE],
        },
        BuiltinSignatureDescriptor {
            label: "[scores, positive, negative] = ratioSentimentScores(documents, Name, Value)",
            inputs: &[DOCUMENTS, OPTIONS],
            outputs: &[COMPOUND, POSITIVE, NEGATIVE],
        },
    ],
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[RATIO_SENTIMENT_SCORES_ERROR_INVALID_INPUT],
};

fn infer(
    request: &runmat_types::CallRequest,
    entry: &BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    super::inference::infer_sentiment(
        request,
        entry,
        3,
        "RM-CATALOG-RATIO-SENTIMENT-ARITY",
        &["Threshold", "SentimentLexicon"],
    )
}

pub(super) const CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "ratioSentimentScores",
    },
    descriptor: &DESCRIPTOR,
    documentation: DOCUMENTATION,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        ..VADER_SENTIMENT_SCORES_CATALOG_ENTRY.contract
    },
    integer_capabilities: &[BuiltinIntegerCapabilityDescriptor {
        form: "scores = ratioSentimentScores(documents, Threshold=integer_threshold)",
        inputs: &[BuiltinIntegerInputCapability {
            name: "Threshold",
            classes: &ALL_INTEGER_CLASSES,
            availability: BuiltinIntegerInputAvailability::Documented,
            scalar_double: BuiltinIntegerScalarDoubleRule::NotApplicable,
            notes: "Convert a nonnegative scalar threshold to the double computation domain.",
        }],
        computation_domain: BuiltinIntegerComputationDomain::FloatingPoint,
        output_class: BuiltinIntegerOutputClassRule::Double,
        overflow: BuiltinIntegerOverflowRule::Error,
        backend: BuiltinIntegerBackendRule::HostOnly,
        overload: BuiltinIntegerOverloadKind::Multiple,
        notes:
            "Thresholds compare against double ratios and do not preserve exact integer arithmetic.",
    }],
    ..VADER_SENTIMENT_SCORES_CATALOG_ENTRY
};

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("ratioSentimentScores"),
    slug: Some("ratiosentimentscores"),
    summary: "Classify tokenized documents by the ratio of positive to negative scores.",
    description: "Pass the result of `tokenizedDocument` to classify each document as positive (`1`), neutral (`0`), or negative (`-1`). A document with no scored tokens returns `0`.",
    keywords: &["sentiment", "text analytics", "lexicon", "tokenizedDocument"],
    related: &["tokenizedDocument", "vaderSentimentScores"],
    sections: &[
        BuiltinDocumentationSection { heading: "Set the neutral range", paragraphs: &[
            "Set `Threshold` to a nonnegative real scalar. The default is `1`. The positive-to-negative magnitude ratio must exceed the threshold for a positive classification. If the reverse ratio exceeds the threshold, the classification is negative. Otherwise it is neutral.",
        ] },
        BuiltinDocumentationSection { heading: "Use domain-specific scores", paragraphs: &[
            "The default uses the VADER sentiment lexicon. Pass `SentimentLexicon` as a table with a lowercase string `Token` column and a real numeric `SentimentScore` column. Unlisted tokens contribute zero. Request the second and third outputs to get the positive and negative sums for each document.",
            "RunMat scores tokens directly. Use `vaderSentimentScores` when you need sentence-level modifiers. On a memory-limited host, the custom lexicon needs temporary space for a row index, and scoring retains only the output columns you request.",
        ] },
    ],
    examples: &[BuiltinExample {
        id: "ratio-sentiment-two-documents", title: "Classify two documents",
        program: "documents = tokenizedDocument([\"The food was delicious.\"; \"It was awful.\"]);\nscores = ratioSentimentScores(documents);",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(scores, [1;-1]));" },
    }],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[],
        verification: &[
            BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Default and custom ratio scores", location: "crates/runmat-runtime/src/builtins/strings/text_analytics/sentiment.rs" },
            BuiltinEvidenceReference { kind: BuiltinEvidenceKind::IntegrationTest, label: "Default and custom ratio scores through compiled calls", location: "crates/runmat-vm/tests/text_analytics.rs" },
        ],
        notes: &[],
    },
    ..super::documentation::DOCUMENTATION
};
