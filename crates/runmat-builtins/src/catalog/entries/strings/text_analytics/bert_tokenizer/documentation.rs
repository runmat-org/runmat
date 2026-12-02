use crate::*;

/// Vocabulary used by the examples: the special tokens and the WordPiece
/// entries that cover "Bidirectional Encoder Representations from
/// Transformers".
macro_rules! vocab {
    () => {
        "vocabulary = [\"[PAD]\" \"[UNK]\" \"[CLS]\" \"[SEP]\" \"bid\" \"##ire\" \"##ction\" \"##al\" \"en\" \"##code\" \"##r\" \"representations\" \"from\" \"transformers\"];\ntokenizer = bertTokenizer(vocabulary);\n"
    };
}

const REFERENCE: &str = "https://www.mathworks.com/help/textanalytics/ref/berttokenizer.html";

macro_rules! example {
    ($id:literal, $title:literal, $program:expr, $output:literal, $assert:expr) => {
        BuiltinExample {
            id: $id,
            title: $title,
            program: $program,
            display_output: Some($output),
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: $assert },
        }
    };
}

macro_rules! evidence {
    () => {
        BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink {
                label: "`crates/runmat-runtime/src/builtins/strings/text_analytics/bert`",
                target: BuiltinDocumentationLinkTarget::Source(
                    "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/strings/text_analytics/bert/mod.rs",
                ),
            }],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "unit",
                location: "builtins::strings::text_analytics::bert::tests",
            }],
            notes: &[],
        }
    };
}

const RELATED: &[&str] = &[
    "bert",
    "bertTokenizer",
    "encode",
    "decode",
    "encodeTokens",
    "subwordTokenize",
    "wordTokenize",
];

const TOKENIZATION: BuiltinDocumentationSection = BuiltinDocumentationSection {
    heading: "How text becomes tokens",
    paragraphs: &[
        "The tokenizer removes control characters, splits the text at whitespace, and places each CJK ideograph in its own word. With `IgnoreCase` set, it lowercases each word; with `StripAccents` set, it removes accents (combining marks after Unicode decomposition). Each punctuation character becomes its own word. Special tokens written in the text, such as `[SEP]`, stay whole.",
        "Each word is then split into subwords by greedy longest-match-first lookup: the longest vocabulary entry that starts the word is taken, and later pieces are looked up with the `##` continuation prefix. A word that cannot be covered, or that is longer than 200 characters, becomes the unknown token.",
        "Token codes are one-based positions in the vocabulary.",
    ],
};

pub(super) const BERT_TOKENIZER: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("bertTokenizer"),
    slug: Some("bertTokenizer"),
    summary: "WordPiece tokenizer that maps text to token codes for BERT networks.",
    description: "`tokenizer = bertTokenizer(vocabulary)` creates a WordPiece BERT tokenizer from a string array or cell array of character vectors. The vocabulary must not repeat entries and must contain the padding, start, unknown and separator tokens. `bertTokenizer(vocabulary, Name=Value)` sets `IgnoreCase` (default true), `StripAccents` (default true), `ContextSize` (default 512), `PaddingToken` (default \"[PAD]\"), `StartToken` (default \"[CLS]\"), `UnknownToken` (default \"[UNK]\") and `SeparatorToken` (default \"[SEP]\"). The properties are read-only after creation. `PaddingCode`, `StartCode`, `UnknownCode` and `SeparatorCode` give the special tokens' codes and `NumTokens` the vocabulary size.",
    keywords: &["bertTokenizer", "BERT", "WordPiece", "tokenizer", "subword", "transformer"],
    related: RELATED,
    sections: &[
        TOKENIZATION,
        BuiltinDocumentationSection {
            heading: "Object functions",
            paragraphs: &[
                "`encode` tokenizes and encodes text; `decode` turns codes back into text; `encodeTokens` encodes words that are already split; `subwordTokenize` returns the subword strings; `wordTokenize` returns the words before subword splitting. Each can also be called as a method, for example `tokenizer.encode(str)`.",
            ],
        },
    ],
    examples: &[example!(
        "create-bert-tokenizer",
        "Create BERT Tokenizer",
        "vocabulary = [\"math\" \"science\" \"engineering\" \"[PAD]\" \"[CLS]\" \"[UNK]\" \"[SEP]\"];\ntokenizer = bertTokenizer(vocabulary)",
        "tokenizer = \n  bertTokenizer with properties:\n\n        IgnoreCase: 1\n      StripAccents: 1\n      PaddingToken: \"[PAD]\"\n       PaddingCode: 4\n        StartToken: \"[CLS]\"\n         StartCode: 5\n      UnknownToken: \"[UNK]\"\n       UnknownCode: 6\n    SeparatorToken: \"[SEP]\"\n     SeparatorCode: 7\n       ContextSize: 512\n         NumTokens: 7",
        "assert(tokenizer.PaddingCode == 4 && tokenizer.StartCode == 5 && tokenizer.UnknownCode == 6 && tokenizer.SeparatorCode == 7); assert(tokenizer.NumTokens == 7 && tokenizer.ContextSize == 512); assert(tokenizer.IgnoreCase && tokenizer.StripAccents);"
    )],
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MATLAB bertTokenizer reference",
        target: BuiltinDocumentationLinkTarget::External(REFERENCE),
    }],
    media: &[],
    evidence: evidence!(),
    introduced: None,
    status: None,
};

pub(super) const BERT: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("bert"),
    slug: Some("bert"),
    summary: "Pretrained BERT encoder network and its tokenizer.",
    description: "`[net, tokenizer] = bert` returns the pretrained BERT-Base (uncased) encoder as an initialized `dlnetwork` and the `bertTokenizer` for its vocabulary. `bert(Model=name)` selects `\"base\"` (12 layers, hidden size 768), `\"tiny\"` (2 layers, 128), `\"mini\"` (4 layers, 256), `\"small\"` (4 layers, 512), `\"large\"` (24 layers, 1024) or `\"multilingual-cased\"` (12 layers, 768, cased). The weights are read from the model folder that `runmat models install bert --model <name>` fills; `bert` reports the install command when the model is not installed.",
    keywords: &["bert", "BERT", "transformer", "pretrained", "dlnetwork", "encoder"],
    related: RELATED,
    sections: &[
        BuiltinDocumentationSection {
            heading: "Network structure",
            paragraphs: &[
                "The network has three sequence inputs: `input_ids` (token codes), `attention_mask` (1 for tokens, 0 for padding) and `seg_ids` (segment codes, 1 or 2). Word, position and segment embeddings are added and layer-normalized. Each encoder block applies multi-head self-attention that ignores padded positions, adds the block input, layer-normalizes, then applies a fully connected layer, GELU and a second fully connected layer, adds and layer-normalizes again. The output layer of the base model is `enc12_layernorm2`; a model with N layers ends in `encN_layernorm2`.",
                "`Y = predict(net, X, mask, segments)` takes the three inputs as 1-by-T-by-B arrays or as `dlarray` objects with format `\"CTB\"`. For formatted inputs, `Y` is a `dlarray` with format `\"CBT\"` and one channel per hidden unit; otherwise `Y` is hidden-size-by-T-by-B.",
                "The learnables are stored in the layers, so `net.Learnables` lists every embedding, attention projection, layer normalization and fully connected parameter.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Options",
            paragraphs: &[
                "`Head=\"document-classifier\"` adds a document classification head after the encoder: `cls_index` takes the first time step (the `[CLS]` token), `cls_fc` is a fully connected layer with `NumClasses` outputs (default 2), and `cls_softmax` turns its output into class scores. `cls_fc` starts with Glorot-uniform weights drawn from the session random stream and zero bias. With the head, `predict` returns `NumClasses`-by-B scores, as a `dlarray` with format `\"CB\"` for formatted inputs. `Head=\"none\"` (the default) returns the encoder alone, and `NumClasses` is ignored.",
                "`DropoutProbability` (default 0.1) sets the probability of the dropout layers and `AttentionDropoutProbability` (default 0.1) that of the self-attention layers; both must be in [0, 1). `predict` does not apply dropout.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Installing models",
            paragraphs: &[
                "`runmat models install bert` downloads the base model; add `--model tiny` (or another name, or `all`) for the others, or `--from <folder>` to install from files you already have. Each file is checked against its published length and SHA-256 digest before it is used. `runmat models list` shows what is installed. Set `RUNMAT_MODEL_DIR` to keep models in another folder.",
            ],
        },
    ],
    examples: &[],
    example_exemption: Some("The examples need an installed pretrained model; the unit tests build the network from small fixture weights and check its structure and predictions."),
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MATLAB bert reference",
        target: BuiltinDocumentationLinkTarget::External(
            "https://www.mathworks.com/help/textanalytics/ref/bert.html",
        ),
    }],
    media: &[],
    evidence: evidence!(),
    introduced: None,
    status: None,
};

pub(super) const DECODE: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("decode"),
    slug: Some("decode"),
    summary: "Convert BERT token codes back to text.",
    description: "`str = decode(tokenizer, tokenCodes)` looks up each one-based code in the tokenizer vocabulary and joins the tokens with spaces, attaching `##` continuation pieces to the token before them. `tokenCodes` is a vector of positive integers of any numeric type; a cell array of code vectors returns a string array of the same size. A code larger than the vocabulary size is an error.",
    keywords: &["decode", "bertTokenizer", "BERT", "token codes"],
    related: RELATED,
    sections: &[TOKENIZATION],
    examples: &[example!(
        "decode-bert-token-codes",
        "Decode BERT Token Codes",
        concat!(vocab!(), "tokenCodes = [3 5 6 7 8 9 10 11 12 13 14 4];\nstr = decode(tokenizer,tokenCodes)"),
        "str = \n    \"[CLS] bidirectional encoder representations from transformers [SEP]\"",
        "assert(str == \"[CLS] bidirectional encoder representations from transformers [SEP]\");"
    )],
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MATLAB bertTokenizer.decode reference",
        target: BuiltinDocumentationLinkTarget::External(
            "https://www.mathworks.com/help/textanalytics/ref/berttokenizer.decode.html",
        ),
    }],
    media: &[],
    evidence: evidence!(),
    introduced: None,
    status: None,
};

pub(super) const ENCODE_TOKENS: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("encodeTokens"),
    slug: Some("encodeTokens"),
    summary: "Encode words that are already split into BERT token codes.",
    description: "`[tokenCodes, segments] = encodeTokens(tokenizer, tokens)` encodes a string array or cell array of character vectors holding one sequence of words, or a tokenizedDocument array holding one sequence per document. Each word is folded and split into subwords as `encode` does. `encodeTokens(tokenizer, tokens1, tokens2)` encodes sentence pairs. `[tokenCodes, segments, idx] = encodeTokens(___)` also returns, for each code, the index of the input word it came from, with NaN for the start and separator tokens. `AddSpecialTokens=false` leaves out the start and separator tokens. `tokenCodes` and `segments` are cell arrays of row vectors, one per sequence.",
    keywords: &["encodeTokens", "bertTokenizer", "BERT", "token codes", "segments"],
    related: RELATED,
    sections: &[TOKENIZATION],
    examples: &[example!(
        "encode-tokens-for-bert",
        "Encode Tokens for BERT Model",
        concat!(vocab!(), "tokens = [\"Bidirectional\" \"Encoder\" \"Representations\" \"from\" \"Transformers\"];\n[tokenCodes,segments,idx] = encodeTokens(tokenizer,tokens)"),
        "tokenCodes = {[3 5 6 7 8 9 10 11 12 13 14 4]}, segments = {ones(1,12)}, idx = [NaN 1 1 1 1 2 2 2 3 4 5 NaN].",
        "assert(isequal(tokenCodes, {[3 5 6 7 8 9 10 11 12 13 14 4]})); assert(isequal(segments, {ones(1,12)})); assert(isequaln(idx, [NaN 1 1 1 1 2 2 2 3 4 5 NaN]));"
    )],
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MATLAB bertTokenizer.encodeTokens reference",
        target: BuiltinDocumentationLinkTarget::External(
            "https://www.mathworks.com/help/textanalytics/ref/berttokenizer.encodetokens.html",
        ),
    }],
    media: &[],
    evidence: evidence!(),
    introduced: None,
    status: None,
};

pub(super) const SUBWORD_TOKENIZE: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("subwordTokenize"),
    slug: Some("subwordTokenize"),
    summary: "Split text into BERT subword tokens.",
    description: "`subwords = subwordTokenize(tokenizer, str)` returns, for each element of the string array, character vector or cell array `str`, a string row of its subword tokens, in a cell array of the same size as `str`. `subwordTokenize(tokenizer, str1, str2)` tokenizes sentence pairs. By default the start token begins each sequence and the separator token ends each sentence; `AddSpecialTokens=false` leaves them out.",
    keywords: &["subwordTokenize", "bertTokenizer", "BERT", "WordPiece", "subword"],
    related: RELATED,
    sections: &[TOKENIZATION],
    examples: &[example!(
        "tokenize-text-into-subwords",
        "Tokenize Text Into Subwords",
        concat!(vocab!(), "str = \"Bidirectional Encoder Representations from Transformers\";\nsubwords = subwordTokenize(tokenizer,str)"),
        "subwords = {[\"[CLS]\" \"bid\" \"##ire\" \"##ction\" \"##al\" \"en\" \"##code\" \"##r\" \"representations\" \"from\" \"transformers\" \"[SEP]\"]}",
        "assert(isequal(subwords{1}, [\"[CLS]\" \"bid\" \"##ire\" \"##ction\" \"##al\" \"en\" \"##code\" \"##r\" \"representations\" \"from\" \"transformers\" \"[SEP]\"]));"
    )],
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MATLAB bertTokenizer.subwordTokenize reference",
        target: BuiltinDocumentationLinkTarget::External(
            "https://www.mathworks.com/help/textanalytics/ref/berttokenizer.subwordtokenize.html",
        ),
    }],
    media: &[],
    evidence: evidence!(),
    introduced: None,
    status: None,
};

pub(super) const WORD_TOKENIZE: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("wordTokenize"),
    slug: Some("wordTokenize"),
    summary: "Split text into the words a BERT tokenizer encodes.",
    description: "`words = wordTokenize(tokenizer, str)` returns, for each element of `str`, a string row of its words after cleanup, case and accent folding and punctuation splitting, in a cell array of the same size as `str`. These are the words that `encode` then splits into subwords.",
    keywords: &["wordTokenize", "bertTokenizer", "BERT", "words"],
    related: RELATED,
    sections: &[TOKENIZATION],
    examples: &[example!(
        "tokenize-text-into-words",
        "Tokenize Text Into Words",
        concat!(vocab!(), "words = wordTokenize(tokenizer,\"Hello, World!\")"),
        "words = {[\"hello\" \",\" \"world\" \"!\"]}",
        "assert(isequal(words{1}, [\"hello\" \",\" \"world\" \"!\"]));"
    )],
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MATLAB bertTokenizer reference",
        target: BuiltinDocumentationLinkTarget::External(REFERENCE),
    }],
    media: &[],
    evidence: evidence!(),
    introduced: None,
    status: None,
};
