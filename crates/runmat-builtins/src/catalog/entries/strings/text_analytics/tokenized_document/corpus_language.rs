use super::*;
use runmat_types::{CallInference, CallRequest, ShapeFact, StorageFact, ValueFact, ValueKindFact};

const ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.CORPUS_LANGUAGE.INVALID_INPUT",
    identifier: Some("RunMat:corpusLanguage:InvalidInput"),
    when: "Text is malformed or does not identify a supported language.",
    message: "corpusLanguage: invalid corpus",
};
const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "language = corpusLanguage(str)",
        inputs: &[BuiltinParamDescriptor {
            name: "str",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "String array, character vector, or cell array of character vectors.",
        }],
        outputs: &[BuiltinParamDescriptor {
            name: "language",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Two-character language code: en, de, ja, or ko.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[ERROR],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![ValueFact::proven(
            ValueKindFact::Character,
            ShapeFact::from(vec![Some(1), Some(2)]),
            StorageFact::Dense,
        )],
        Vec::new(),
    )
}

pub(super) const CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "corpusLanguage",
    },
    descriptor: &DESCRIPTOR,
    documentation: DOCUMENTATION,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        ..TOKENIZED_DOCUMENT_CATALOG_ENTRY.contract
    },
    integer_audit: None,
    ..TOKENIZED_DOCUMENT_CATALOG_ENTRY
};

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("corpusLanguage"),
    slug: Some("corpuslanguage"),
    summary: "Detect the language of a body of text.",
    description: "Pass a string array, character vector, or cell array of character vectors. RunMat analyzes the input as one corpus and returns a character vector: `en` for English, `de` for German, `ja` for Japanese, or `ko` for Korean.",
    keywords: &["language detection", "text analytics", "corpus"],
    related: &["tokenizedDocument"],
    sections: &[BuiltinDocumentationSection {
        heading: "Choose representative text",
        paragraphs: &[
            "Several sentences usually give a better result than a short fragment. RunMat uses the Whatlang classifier locally, with the four supported languages enabled. A corpus with no identifiable text raises an error.",
            "Classification currently requires an unrestricted host workspace.",
        ],
    }],
    examples: &[BuiltinExample {
        id: "detect-german-corpus", title: "Detect German text",
        program: "text = [\"Die Ergebnisse der Untersuchung sind eindeutig.\"; \"Die Temperatur ist über Nacht gestiegen.\"];\nlanguage = corpusLanguage(text);",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(strcmp(language, 'de'));" },
    }],
    example_exemption: None,
    faqs: &[], links: &[], media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Four corpus languages and input types", location: "crates/runmat-runtime/src/builtins/strings/text_analytics/documents/corpus_language/tests.rs" }],
        notes: &[],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
