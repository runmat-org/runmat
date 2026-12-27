//! Catalog entries of `bertTokenizer` and its methods `decode`,
//! `encodeTokens`, `subwordTokenize` and `wordTokenize`. The tokenizer form
//! of `encode` is documented on the shared `encode` entry.

use crate::*;

mod documentation;

const ANY_IN: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "args",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Tokenizer, text or tokens, and name-value arguments.",
}];

macro_rules! output {
    ($name:literal, $description:literal) => {
        BuiltinParamDescriptor {
            name: $name,
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: $description,
        }
    };
}

macro_rules! descriptor {
    ($descriptor:ident, $error:ident, $code:literal, $identifier:literal, $message:literal, $mode:expr, [$($label:literal => [$($out:expr),*]),*]) => {
        pub const $error: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
            code: $code,
            identifier: Some($identifier),
            when: "Inputs do not match a documented call form.",
            message: $message,
        };
        pub const $descriptor: BuiltinDescriptor = BuiltinDescriptor {
            signatures: &[$(BuiltinSignatureDescriptor {
                label: $label,
                inputs: &ANY_IN,
                outputs: &[$($out),*],
            }),*],
            output_mode: $mode,
            completion_policy: BuiltinCompletionPolicy::Public,
            errors: &[$error],
        };
    };
}

descriptor!(
    BERT_TOKENIZER_DESCRIPTOR,
    BERT_TOKENIZER_ERROR_INVALID_INPUT,
    "RM.BERTTOKENIZER.INVALID_INPUT",
    "RunMat:bertTokenizer:InvalidInput",
    "bertTokenizer: invalid input",
    BuiltinOutputMode::Fixed,
    [
        "tokenizer = bertTokenizer(vocabulary)" => [output!("tokenizer", "bertTokenizer object.")],
        "tokenizer = bertTokenizer(vocabulary, Name=Value)" => [output!("tokenizer", "bertTokenizer object.")]
    ]
);
pub const BERT_ERROR_INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.BERT.INVALID_INPUT",
    identifier: Some("RunMat:bert:InvalidInput"),
    when: "Inputs do not match a documented call form.",
    message: "bert: invalid input",
};
const BERT_OUTPUTS: &[BuiltinParamDescriptor] = &[
    output!("net", "Pretrained BERT dlnetwork."),
    output!("tokenizer", "bertTokenizer for the model."),
];
pub const BERT_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "[net, tokenizer] = bert",
            inputs: &[],
            outputs: BERT_OUTPUTS,
        },
        BuiltinSignatureDescriptor {
            label: "[net, tokenizer] = bert(Model=name)",
            inputs: &[BuiltinParamDescriptor {
                name: "Name,Value",
                ty: BuiltinParamType::NameValuePairs,
                arity: BuiltinParamArity::Variadic,
                default: None,
                description: "Model, classifier and dropout options.",
            }],
            outputs: BERT_OUTPUTS,
        },
    ],
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BERT_ERROR_INVALID_INPUT],
};

fn infer_bert(
    request: &runmat_types::CallRequest,
    entry: &BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    let mut diagnostics = Vec::new();
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        diagnostics.push(crate::catalog::inference::argument_error(
            "RM.BERT.INVALID_INPUT",
            "bert requires paired options",
            request.arguments.len().saturating_sub(1),
        ));
    }
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![runmat_types::ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue); 2],
        diagnostics,
    )
}

descriptor!(
    DECODE_DESCRIPTOR,
    DECODE_ERROR_INVALID_INPUT,
    "RM.DECODE.INVALID_INPUT",
    "RunMat:decode:InvalidInput",
    "decode: invalid input",
    BuiltinOutputMode::Fixed,
    ["str = decode(tokenizer, tokenCodes)" => [output!("str", "Decoded text.")]]
);
descriptor!(
    ENCODE_TOKENS_DESCRIPTOR,
    ENCODE_TOKENS_ERROR_INVALID_INPUT,
    "RM.ENCODETOKENS.INVALID_INPUT",
    "RunMat:encodeTokens:InvalidInput",
    "encodeTokens: invalid input",
    BuiltinOutputMode::ByRequestedOutputCount,
    [
        "[tokenCodes, segments] = encodeTokens(tokenizer, tokens)" => [output!("tokenCodes", "Cell array of token code rows."), output!("segments", "Cell array of segment rows.")],
        "[tokenCodes, segments] = encodeTokens(tokenizer, tokens1, tokens2)" => [output!("tokenCodes", "Cell array of token code rows."), output!("segments", "Cell array of segment rows.")],
        "[tokenCodes, segments, idx] = encodeTokens(___, AddSpecialTokens=tf)" => [output!("tokenCodes", "Cell array of token code rows."), output!("segments", "Cell array of segment rows."), output!("idx", "Input token index of each code; NaN for special tokens.")]
    ]
);
descriptor!(
    SUBWORD_TOKENIZE_DESCRIPTOR,
    SUBWORD_TOKENIZE_ERROR_INVALID_INPUT,
    "RM.SUBWORDTOKENIZE.INVALID_INPUT",
    "RunMat:subwordTokenize:InvalidInput",
    "subwordTokenize: invalid input",
    BuiltinOutputMode::Fixed,
    [
        "subwords = subwordTokenize(tokenizer, str)" => [output!("subwords", "Cell array of subword string rows.")],
        "subwords = subwordTokenize(tokenizer, str1, str2)" => [output!("subwords", "Cell array of subword string rows.")],
        "subwords = subwordTokenize(___, AddSpecialTokens=tf)" => [output!("subwords", "Cell array of subword string rows.")]
    ]
);
descriptor!(
    WORD_TOKENIZE_DESCRIPTOR,
    WORD_TOKENIZE_ERROR_INVALID_INPUT,
    "RM.WORDTOKENIZE.INVALID_INPUT",
    "RunMat:wordTokenize:InvalidInput",
    "wordTokenize: invalid input",
    BuiltinOutputMode::Fixed,
    ["words = wordTokenize(tokenizer, str)" => [output!("words", "Cell array of word string rows.")]]
);

fn infer_one(
    request: &runmat_types::CallRequest,
    entry: &BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    crate::catalog::inference::finish_fixed(
        entry,
        request,
        runmat_types::ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue),
        Vec::new(),
    )
}

fn infer_encode_tokens(
    request: &runmat_types::CallRequest,
    entry: &BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    let unknown = || runmat_types::ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue);
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![unknown(), unknown(), unknown()],
        Vec::new(),
    )
}

/// Tokenizer functions: deterministic, may suspend on gathering, may throw.
const TOKENIZER_EFFECTS: (BuiltinPurity, &[runmat_types::EffectKind]) = (
    BuiltinPurity::Pure,
    &[
        runmat_types::EffectKind::MaySuspend,
        runmat_types::EffectKind::MayThrow,
    ],
);
/// `bert` draws the document-classifier head's initial weights from the
/// session random stream.
const BERT_EFFECTS: (BuiltinPurity, &[runmat_types::EffectKind]) = (
    BuiltinPurity::Impure,
    &[
        runmat_types::EffectKind::Randomness,
        runmat_types::EffectKind::MaySuspend,
        runmat_types::EffectKind::MayThrow,
    ],
);

macro_rules! entry {
    ($entry:ident, $name:literal, $doc:expr, $descriptor:expr, $infer:path) => {
        entry!($entry, $name, $doc, $descriptor, $infer, TOKENIZER_EFFECTS);
    };
    ($entry:ident, $name:literal, $doc:expr, $descriptor:expr, $infer:path, $effects:expr) => {
        pub const $entry: BuiltinCatalogEntry = BuiltinCatalogEntry {
            audience: BuiltinCatalogAudience::Public,
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            identity: BuiltinCatalogIdentity { name: $name },
            category: "strings/text_analytics",
            documentation: $doc,
            descriptor: $descriptor,
            contract: BuiltinContractDeclaration {
                maturity: BuiltinContractMaturity::DynamicByDesign,
                inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new($infer)),
                compatibility: BuiltinCompatibility::Matlab,
                async_behavior: BuiltinAsyncBehavior::MaySuspend,
                purity: $effects.0,
                semantic_kind: BuiltinSemanticKind::General,
                workspace_effect: None,
                environment_effect: None,
                effects: $effects.1,
                capabilities: &[],
            },
            placement: BuiltinPlacementContract {
                preparation: BuiltinOperandPreparation::RuntimeOwned,
                portability: BuiltinPortability::NativeAndWasm,
                accelerator: BuiltinAcceleratorPolicy::Forbidden,
                residency: BuiltinResidencyPolicy::Host,
                fusion: BuiltinFusionPolicy::Boundary,
                distributed: BuiltinDistributedPolicy::Unsupported,
            },
            link: BuiltinLinkContract {
                reachability: BuiltinReachability::Always,
                policy: BuiltinLinkPolicy::PortableRuntime,
                execution_stack: runmat_types::ExecutionStackRequirement::Any,
                artifact_dependencies: &[],
            },
            bindings: &REQUIRED_DEFAULT_BINDING,
            extensions: &[],
            integer_capabilities: &[],
            integer_audit: None,
            suppress_auto_output: false,
        };
    };
}

entry!(
    BERT_TOKENIZER_CATALOG_ENTRY,
    "bertTokenizer",
    documentation::BERT_TOKENIZER,
    &BERT_TOKENIZER_DESCRIPTOR,
    infer_one
);
entry!(
    BERT_CATALOG_ENTRY,
    "bert",
    documentation::BERT,
    &BERT_DESCRIPTOR,
    infer_bert,
    BERT_EFFECTS
);
entry!(
    DECODE_CATALOG_ENTRY,
    "decode",
    documentation::DECODE,
    &DECODE_DESCRIPTOR,
    infer_one
);
entry!(
    ENCODE_TOKENS_CATALOG_ENTRY,
    "encodeTokens",
    documentation::ENCODE_TOKENS,
    &ENCODE_TOKENS_DESCRIPTOR,
    infer_encode_tokens
);
entry!(
    SUBWORD_TOKENIZE_CATALOG_ENTRY,
    "subwordTokenize",
    documentation::SUBWORD_TOKENIZE,
    &SUBWORD_TOKENIZE_DESCRIPTOR,
    infer_one
);
entry!(
    WORD_TOKENIZE_CATALOG_ENTRY,
    "wordTokenize",
    documentation::WORD_TOKENIZE,
    &WORD_TOKENIZE_DESCRIPTOR,
    infer_one
);

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &BERT_CATALOG_ENTRY,
    &BERT_TOKENIZER_CATALOG_ENTRY,
    &DECODE_CATALOG_ENTRY,
    &ENCODE_TOKENS_CATALOG_ENTRY,
    &SUBWORD_TOKENIZE_CATALOG_ENTRY,
    &WORD_TOKENIZE_CATALOG_ENTRY,
];
