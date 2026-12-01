use super::pretrained::{admit_bert_files, expected_parameters, BertModel, PublishedFile};
use super::tokenizer::{SpecialTokens, Tokenizer};
use super::weights::{read_arrays, write_arrays};

const DOC_VOCABULARY: [&str; 15] = [
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "bid",
    "##ire",
    "##ction",
    "##al",
    "en",
    "##code",
    "##r",
    "representations",
    "from",
    "transformers",
    ",",
];

fn tokenizer() -> Tokenizer {
    Tokenizer::new(
        DOC_VOCABULARY.iter().map(|s| s.to_string()).collect(),
        true,
        true,
        512,
        SpecialTokens::default(),
    )
    .unwrap()
}

#[test]
fn bert_tokenizer_segments_words_greedily_and_decodes_continuations() {
    let t = tokenizer();
    let encoded = t.encode_text(
        "Bidirectional Encoder Representations from Transformers",
        None,
        true,
    );
    assert_eq!(encoded.codes, vec![3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 4]);
    assert_eq!(encoded.segments, vec![1; 12]);
    assert_eq!(
        t.decode(&encoded.codes).unwrap(),
        "[CLS] bidirectional encoder representations from transformers [SEP]"
    );
    // Uncoverable words become one unknown code; punctuation splits.
    let encoded = t.encode_text("Bidi, FROM xyz", None, false);
    assert_eq!(encoded.codes, vec![2, 15, 13, 2]);
    assert_eq!(encoded.words, vec![Some(1), Some(2), Some(3), Some(4)]);
}

#[test]
fn bert_tokenizer_pairs_number_segments_and_fold_accents() {
    let t = tokenizer();
    let encoded = t.encode_text("From", Some("Fróm"), true);
    assert_eq!(encoded.codes, vec![3, 13, 4, 13, 4]);
    assert_eq!(encoded.segments, vec![1, 1, 1, 2, 2]);
    assert_eq!(t.words("a\u{0}b\tc 中文"), vec!["ab", "c", "中", "文"]);
    let cased = Tokenizer::new(
        DOC_VOCABULARY.iter().map(|s| s.to_string()).collect(),
        false,
        false,
        512,
        SpecialTokens::default(),
    )
    .unwrap();
    assert_eq!(cased.words("Fróm"), vec!["Fróm"]);
    assert_eq!(cased.encode_text("From", None, false).codes, vec![2]);
}

#[test]
fn bert_tokenizer_rejects_repeats_and_missing_special_tokens() {
    let repeated = Tokenizer::new(
        vec!["a".into(), "a".into()],
        true,
        true,
        512,
        SpecialTokens::default(),
    );
    assert!(repeated.unwrap_err().contains("repeated"));
    let missing = Tokenizer::new(
        vec!["[PAD]".into(), "[CLS]".into(), "[SEP]".into()],
        true,
        true,
        512,
        SpecialTokens::default(),
    );
    assert!(missing.unwrap_err().contains("UnknownToken"));
}

const FIXTURE: BertModel = BertModel {
    name: "fixture",
    description: "test",
    layers: 1,
    hidden: 4,
    heads: 2,
    intermediate: 8,
    vocabulary: 15,
    ignore_case: true,
    files: [PublishedFile {
        name: "",
        url: "",
        sha256: "",
        bytes: 0,
    }; 3],
};

fn fixture_weights(prefix: &str) -> Vec<u8> {
    let params = expected_parameters(&FIXTURE, 8, 2);
    let values: Vec<Vec<f32>> = params
        .iter()
        .map(|(_, shape)| {
            (0..shape.iter().product::<usize>())
                .map(|i| i as f32 * 0.5)
                .collect()
        })
        .collect();
    let keys: Vec<String> = params
        .iter()
        .map(|(key, _)| format!("{prefix}{key}"))
        .collect();
    let arrays: Vec<(&str, &[usize], &[f32])> = keys
        .iter()
        .zip(&params)
        .zip(&values)
        .map(|((key, (_, shape)), values)| (key.as_str(), shape.as_slice(), values.as_slice()))
        .collect();
    write_arrays(&arrays)
}

fn fixture_config() -> Vec<u8> {
    br#"{"hidden_size": 4, "num_hidden_layers": 1, "num_attention_heads": 2,
        "intermediate_size": 8, "vocab_size": 15, "max_position_embeddings": 8,
        "type_vocab_size": 2, "hidden_act": "gelu"}"#
        .to_vec()
}

#[test]
fn bert_installed_files_are_admitted_with_their_parameter_shapes() {
    let vocabulary = DOC_VOCABULARY.join("\n") + "\n";
    for prefix in ["", "bert/"] {
        let weights = fixture_weights(prefix);
        let installed =
            admit_bert_files(&FIXTURE, &fixture_config(), vocabulary.as_bytes(), weights).unwrap();
        assert_eq!(installed.tokenizer.vocabulary.len(), 15);
        assert_eq!(installed.max_positions, 8);
        let word = &installed.arrays["embeddings/word_embeddings/embedding"];
        assert_eq!(word.shape, vec![15, 4]);
        assert_eq!(word.values(&installed.weights)[3], 1.5);
    }
}

#[test]
fn bert_installed_files_report_missing_or_mismatched_parts() {
    let vocabulary = DOC_VOCABULARY.join("\n") + "\n";
    let short = DOC_VOCABULARY[..14].join("\n");
    let error = admit_bert_files(
        &FIXTURE,
        &fixture_config(),
        short.as_bytes(),
        fixture_weights(""),
    )
    .err()
    .unwrap();
    assert!(error.contains("has 14 entries"), "{error}");
    let wrong = br#"{"hidden_size": 8}"#;
    assert!(
        admit_bert_files(&FIXTURE, wrong, vocabulary.as_bytes(), fixture_weights(""))
            .err()
            .unwrap()
            .contains("num_hidden_layers")
    );
    let partial = write_arrays(&[("embeddings/LayerNorm/bias", &[4], &[0.0; 4])]);
    let error = admit_bert_files(&FIXTURE, &fixture_config(), vocabulary.as_bytes(), partial)
        .err()
        .unwrap();
    assert!(error.contains("missing parameter"), "{error}");
    let mut truncated = fixture_weights("");
    truncated.truncate(truncated.len() - 3);
    assert!(read_arrays(&truncated).is_err());
}
