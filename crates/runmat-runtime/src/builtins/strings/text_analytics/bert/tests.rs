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

// ------------------------------------------------------------------ network

/// Small, varied weights so attention and layer normalization see distinct
/// values; the final layer normalization is the identity affine map.
fn varied_weights() -> Vec<u8> {
    let params = expected_parameters(&FIXTURE, 8, 2);
    let values: Vec<Vec<f32>> = params
        .iter()
        .enumerate()
        .map(|(k, (key, shape))| {
            let n = shape.iter().product::<usize>();
            if key.ends_with("output/LayerNorm/scale") {
                return vec![1.0; n];
            }
            if key.ends_with("output/LayerNorm/bias") {
                return vec![0.0; n];
            }
            (0..n)
                .map(|i| (i as f32 * 0.37 + k as f32 * 1.3).sin() * 0.4)
                .collect()
        })
        .collect();
    let arrays: Vec<(&str, &[usize], &[f32])> = params
        .iter()
        .zip(&values)
        .map(|((key, shape), values)| (key.as_str(), shape.as_slice(), values.as_slice()))
        .collect();
    write_arrays(&arrays)
}

fn fixture_network() -> runmat_value::ObjectInstance {
    fixture_network_with(&super::BertOptions::default())
}

fn fixture_network_with(options: &super::BertOptions) -> runmat_value::ObjectInstance {
    let vocabulary = DOC_VOCABULARY.join("\n") + "\n";
    let installed = admit_bert_files(
        &FIXTURE,
        &fixture_config(),
        vocabulary.as_bytes(),
        varied_weights(),
    )
    .unwrap();
    match super::network_from_installed(&FIXTURE, &installed, options).unwrap() {
        runmat_value::Value::Object(object) => object,
        other => panic!("expected a dlnetwork, got {other:?}"),
    }
}

fn codes(values: &[f64], batch: usize) -> runmat_value::Value {
    let time = values.len() / batch;
    runmat_value::Value::Tensor(
        runmat_value::Tensor::new(values.to_vec(), vec![1, time, batch]).unwrap(),
    )
}

fn predict(
    net: &runmat_value::ObjectInstance,
    ids: &[f64],
    mask: &[f64],
    seg: &[f64],
    batch: usize,
) -> (Vec<f64>, Vec<usize>) {
    use crate::builtins::deep_learning::model::bert::predict;
    let (a, b, c) = (codes(ids, batch), codes(mask, batch), codes(seg, batch));
    let out = predict(net, [&a, &b, &c]).unwrap();
    match &out[0] {
        runmat_value::Value::Tensor(t) => (
            crate::builtins::common::tensor::tensor_values_f64(t),
            t.shape().to_vec(),
        ),
        other => panic!("expected numeric output, got {other:?}"),
    }
}

#[test]
fn bert_network_has_the_documented_layer_graph() {
    let net = fixture_network();
    let layers = match net.property("LayerNames") {
        Some(runmat_value::Value::StringArray(names)) => names.data().len(),
        other => panic!("LayerNames: {other:?}"),
    };
    // 3 inputs, 6 embedding layers, 10 per encoder block.
    assert_eq!(layers, 3 + 6 + 10);
    assert_bert_ports(&net);
}

fn assert_bert_ports(net: &runmat_value::ObjectInstance) {
    use runmat_value::Value;
    let names = |property: &str| match net.property(property) {
        Some(Value::Cell(cell)) => cell
            .data()
            .iter()
            .map(|value| {
                crate::builtins::strings::core::compat::scalar_text(value, "test").unwrap()
            })
            .collect::<Vec<_>>(),
        other => panic!("{property}: {other:?}"),
    };
    assert_eq!(
        names("InputNames"),
        ["input_ids", "attention_mask", "seg_ids"]
    );
    assert_eq!(names("OutputNames"), ["enc1_layernorm2"]);
    let Some(Value::Object(connections)) = net.property("Connections") else {
        panic!("Connections is a table");
    };
    assert_eq!(
        crate::builtins::table::table_height(connections).unwrap(),
        8 + 13
    );
    assert_eq!(
        crate::builtins::deep_learning::model::bert::learnable_count(net).unwrap(),
        5 + 16
    );
    assert!(matches!(
        net.property("Initialized"),
        Some(Value::Bool(true))
    ));
}

#[test]
fn bert_predict_returns_normalized_hidden_states_per_token() {
    let net = fixture_network();
    let (out, shape) = predict(
        &net,
        &[3.0, 12.0, 13.0, 4.0],
        &[1.0; 4],
        &[1.0, 1.0, 1.0, 2.0],
        1,
    );
    assert_eq!(shape, vec![4, 4, 1]);
    for token in out.chunks(4) {
        let mean = token.iter().sum::<f64>() / 4.0;
        let var = token.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 4.0;
        assert!(mean.abs() < 1e-9, "mean {mean}");
        assert!((var - 1.0).abs() < 1e-6, "variance {var}");
    }
    // Different tokens give different hidden states.
    assert!(out[0..4] != out[4..8]);
}

#[test]
fn bert_predict_ignores_masked_padding_and_runs_batches_independently() {
    let net = fixture_network();
    let (short, _) = predict(&net, &[3.0, 12.0, 4.0], &[1.0; 3], &[1.0; 3], 1);
    let (padded, shape) = predict(
        &net,
        &[3.0, 12.0, 4.0, 1.0, 1.0],
        &[1.0, 1.0, 1.0, 0.0, 0.0],
        &[1.0; 5],
        1,
    );
    assert_eq!(shape, vec![4, 5, 1]);
    for (a, b) in short.iter().zip(&padded[..12]) {
        assert!((a - b).abs() < 1e-12);
    }
    // Unmasked padding changes the result.
    let (unmasked, _) = predict(&net, &[3.0, 12.0, 4.0, 1.0, 1.0], &[1.0; 5], &[1.0; 5], 1);
    assert!(unmasked[..12]
        .iter()
        .zip(&padded[..12])
        .any(|(a, b)| (a - b).abs() > 1e-9));
    // Two sequences in one batch match separate calls.
    let (other, _) = predict(&net, &[3.0, 13.0, 4.0], &[1.0; 3], &[1.0; 3], 1);
    let (both, shape) = predict(
        &net,
        &[3.0, 12.0, 4.0, 3.0, 13.0, 4.0],
        &[1.0; 6],
        &[1.0; 6],
        2,
    );
    assert_eq!(shape, vec![4, 3, 2]);
    assert_eq!(&both[..12], &short[..]);
    assert_eq!(&both[12..], &other[..]);
}

#[test]
fn bert_predict_rejects_codes_outside_the_vocabulary_and_mismatched_inputs() {
    use crate::builtins::deep_learning::model::bert::predict;
    let net = fixture_network();
    let (a, m, s) = (
        codes(&[3.0, 16.0], 1),
        codes(&[1.0, 1.0], 1),
        codes(&[1.0, 1.0], 1),
    );
    let error = predict(&net, [&a, &m, &s]).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("input_ids must be integers from 1 to 15"),
        "{error}"
    );
    let short = codes(&[1.0], 1);
    let ids = codes(&[3.0, 4.0], 1);
    let error = predict(&net, [&ids, &short, &s]).unwrap_err();
    assert!(
        error.to_string().contains("same batch and time sizes"),
        "{error}"
    );
    let long = codes(&[3.0; 9], 1);
    let ones = codes(&[1.0; 9], 1);
    let error = predict(&net, [&long, &ones, &ones]).unwrap_err();
    assert!(error.to_string().contains("at most 8"), "{error}");
}

#[test]
fn bert_reports_the_install_command_when_the_model_is_missing() {
    let dir = std::env::temp_dir().join(format!("runmat-bert-missing-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::env::set_var(super::pretrained::MODEL_DIR_VARIABLE, &dir);
    let model = super::pretrained::bert_model("tiny").unwrap();
    let error = match super::read_installed(model) {
        Ok(_) => panic!("nothing is installed"),
        Err(error) => error.to_string(),
    };
    std::env::remove_var(super::pretrained::MODEL_DIR_VARIABLE);
    assert!(
        error.contains("runmat models install bert --model tiny"),
        "{error}"
    );
    assert!(error.contains("is not installed"), "{error}");
}

/// Two classes over the fixture's hidden size 4, column-major.
const HEAD_WEIGHTS: [f64; 8] = [0.5, -0.25, 1.0, 0.75, -1.5, 0.2, 0.3, -0.6];

fn classifier_network() -> runmat_value::ObjectInstance {
    fixture_network_with(&super::BertOptions {
        classifier: Some(super::ClassifierHead {
            classes: 2,
            weights: HEAD_WEIGHTS.to_vec(),
        }),
        ..super::BertOptions::default()
    })
}

#[test]
fn bert_document_classifier_head_adds_index_fully_connected_and_softmax() {
    use runmat_value::Value;
    let net = classifier_network();
    let names = match net.property("LayerNames") {
        Some(Value::StringArray(names)) => names.data().to_vec(),
        other => panic!("LayerNames: {other:?}"),
    };
    assert_eq!(names.len(), 3 + 6 + 10 + 3);
    assert_eq!(
        names[names.len() - 3..],
        ["cls_index", "cls_fc", "cls_softmax"]
    );
    let Some(Value::Cell(outputs)) = net.property("OutputNames") else {
        panic!("OutputNames is a cell");
    };
    assert_eq!(
        crate::builtins::strings::core::compat::scalar_text(&outputs.data()[0], "test").unwrap(),
        "cls_softmax"
    );
    let Some(Value::Object(connections)) = net.property("Connections") else {
        panic!("Connections is a table");
    };
    assert_eq!(
        crate::builtins::table::table_height(connections).unwrap(),
        8 + 13 + 3
    );
    use crate::builtins::deep_learning::model::bert::layer_property;
    assert!(matches!(
        layer_property(&net, "cls_index", "Index"),
        Some(Value::String(index)) if index.as_str() == Some("first")
    ));
    match layer_property(&net, "cls_fc", "Weights") {
        Some(Value::Tensor(weights)) => assert_eq!(weights.shape(), [2, 4]),
        other => panic!("cls_fc Weights: {other:?}"),
    }
    // cls_fc adds Weights and Bias.
    assert_eq!(
        crate::builtins::deep_learning::model::bert::learnable_count(&net).unwrap(),
        5 + 16 + 2
    );
}

#[test]
fn bert_document_classifier_scores_the_first_token() {
    let headless = fixture_network();
    let net = classifier_network();
    let ids = [3.0, 12.0, 13.0, 4.0, 3.0, 13.0, 4.0, 1.0];
    let mask = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0];
    let seg = [1.0; 8];
    let (hidden, _) = predict(&headless, &ids, &mask, &seg, 2);
    let (scores, shape) = predict(&net, &ids, &mask, &seg, 2);
    assert_eq!(shape, vec![2, 2]);
    for b in 0..2 {
        // Unformatted headless output is h x T x B: the [CLS] state of
        // sequence b starts at b * h * T.
        let cls = &hidden[b * 16..b * 16 + 4];
        let logits: Vec<f64> = (0..2)
            .map(|k| (0..4).map(|c| HEAD_WEIGHTS[c * 2 + k] * cls[c]).sum())
            .collect();
        let max = logits[0].max(logits[1]);
        let total: f64 = logits.iter().map(|l| (l - max).exp()).sum();
        for k in 0..2 {
            let expected = (logits[k] - max).exp() / total;
            assert!((scores[b * 2 + k] - expected).abs() < 1e-12, "{scores:?}");
        }
    }
    assert!(scores[0..2] != scores[2..4]);
}

#[test]
fn bert_arguments_parse_head_classes_and_dropout() {
    let text = |s: &str| runmat_value::Value::string(s.to_string());
    let num = runmat_value::Value::Num;
    let args = super::bert_arguments(&[
        text("Model"),
        text("tiny"),
        text("Head"),
        text("document-classifier"),
        text("NumClasses"),
        num(5.0),
        text("DropoutProbability"),
        num(0.25),
        text("AttentionDropoutProbability"),
        num(0.0),
    ])
    .unwrap();
    assert_eq!(args.model, "tiny");
    assert_eq!(args.classifier, Some(5));
    assert_eq!((args.dropout, args.attention_dropout), (0.25, 0.0));
    let default = super::bert_arguments(&[text("Head"), text("document-classifier")]).unwrap();
    assert_eq!(default.classifier, Some(2));
    let headless = super::bert_arguments(&[text("NumClasses"), num(3.0)]).unwrap();
    assert_eq!(headless.classifier, None);
    for (name, value, message) in [
        ("Head", text("tagger"), "Head must be"),
        ("NumClasses", num(0.0), "positive integer"),
        ("NumClasses", num(2.5), "positive integer"),
        ("DropoutProbability", num(1.0), "[0, 1)"),
    ] {
        let error = super::bert_arguments(&[text(name), value])
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains(message), "{error}");
    }
}

#[test]
fn bert_dropout_options_reach_the_layers() {
    use crate::builtins::deep_learning::model::bert::layer_property;
    use runmat_value::Value;
    let net = fixture_network_with(&super::BertOptions {
        dropout: 0.3,
        attention_dropout: 0.2,
        classifier: None,
    });
    for layer in ["emb_dropout", "enc1_dropout1", "enc1_dropout2"] {
        assert!(
            matches!(layer_property(&net, layer, "Probability"), Some(Value::Num(p)) if p == 0.3),
            "{layer}"
        );
    }
    assert!(matches!(
        layer_property(&net, "enc1_attention", "DropoutProbability"),
        Some(Value::Num(p)) if p == 0.2
    ));
}
