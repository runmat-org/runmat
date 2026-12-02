//! Pretrained BERT models: the pinned published files of each `Model`
//! option, where an installed model lives, and the check that an installed
//! folder holds a complete, consistent model.
//!
//! RunMat never bundles the weights. `runmat models install bert` downloads
//! the files listed here from the model publisher's repository at a pinned
//! revision and verifies each file's SHA-256 digest and length.

use std::path::{Path, PathBuf};

use super::tokenizer::{SpecialTokens, Tokenizer};
use super::weights::{read_arrays, StoredArray};

/// One file of a published model.
#[derive(Clone, Copy, Debug)]
pub struct PublishedFile {
    pub name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub bytes: u64,
}

/// One `bert(Model=...)` option.
#[derive(Clone, Copy, Debug)]
pub struct BertModel {
    pub name: &'static str,
    pub description: &'static str,
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub vocabulary: usize,
    pub ignore_case: bool,
    pub files: [PublishedFile; 3],
}

pub const CONFIG_FILE: &str = "config.json";
pub const VOCABULARY_FILE: &str = "vocab.txt";
pub const WEIGHTS_FILE: &str = "flax_model.msgpack";

const UNCASED_VOCABULARY_SHA256: &str =
    "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3";

macro_rules! published {
    ($repo:literal, $rev:literal, $config:literal, $config_len:literal, $vocab:expr, $vocab_len:literal, $weights:literal, $weights_len:literal) => {
        [
            PublishedFile {
                name: CONFIG_FILE,
                url: concat!(
                    "https://huggingface.co/",
                    $repo,
                    "/resolve/",
                    $rev,
                    "/config.json"
                ),
                sha256: $config,
                bytes: $config_len,
            },
            PublishedFile {
                name: VOCABULARY_FILE,
                url: concat!(
                    "https://huggingface.co/",
                    $repo,
                    "/resolve/",
                    $rev,
                    "/vocab.txt"
                ),
                sha256: $vocab,
                bytes: $vocab_len,
            },
            PublishedFile {
                name: WEIGHTS_FILE,
                url: concat!(
                    "https://huggingface.co/",
                    $repo,
                    "/resolve/",
                    $rev,
                    "/flax_model.msgpack"
                ),
                sha256: $weights,
                bytes: $weights_len,
            },
        ]
    };
}

/// The six documented models, pinned to the publisher's revisions (all
/// released under the Apache License 2.0).
pub const BERT_MODELS: [BertModel; 6] = [
    BertModel {
        name: "base",
        description: "BERT-Base, uncased: 12 layers, hidden size 768, 12 attention heads",
        layers: 12,
        hidden: 768,
        heads: 12,
        intermediate: 3072,
        vocabulary: 30522,
        ignore_case: true,
        files: published!(
            "google-bert/bert-base-uncased",
            "86b5e0934494bd15c9632b12f734a8a67f723594",
            "7160e1553ad2ca51d8c1cb066be533db31826e12d173824c1bb0cb1a4f187d20",
            570,
            UNCASED_VOCABULARY_SHA256,
            231508,
            "ea201fabe466ef7182f1f687fb5be4b62a73d3a78883f11264ff7f682cdb54bf",
            438064459
        ),
    },
    BertModel {
        name: "tiny",
        description: "BERT-Tiny, uncased: 2 layers, hidden size 128, 2 attention heads",
        layers: 2,
        hidden: 128,
        heads: 2,
        intermediate: 512,
        vocabulary: 30522,
        ignore_case: true,
        files: published!(
            "google/bert_uncased_L-2_H-128_A-2",
            "30b0a37ccaaa32f332884b96992754e246e48c5f",
            "508e1f01aae55d73355cbdd82609be2f43ba5a0d3428837adbe56cf8391f8b39",
            382,
            UNCASED_VOCABULARY_SHA256,
            231508,
            "d1f885a549870769ba8b61c96b051ed6a98b68573062f03fd806fcaa9712eeb4",
            17545101
        ),
    },
    BertModel {
        name: "mini",
        description: "BERT-Mini, uncased: 4 layers, hidden size 256, 4 attention heads",
        layers: 4,
        hidden: 256,
        heads: 4,
        intermediate: 1024,
        vocabulary: 30522,
        ignore_case: true,
        files: published!(
            "google/bert_uncased_L-4_H-256_A-4",
            "387825ce42dbb39b87911cdf8e383ee3b25184f8",
            "61716a972c73e9cc1d6f1165e27e577c1f4012a3cc480e431f427a78d5071ece",
            383,
            UNCASED_VOCABULARY_SHA256,
            231508,
            "06d158b4f8aa247eda35a2ae0c44001515e1ddae017ea9592256935de0de4775",
            44684843
        ),
    },
    BertModel {
        name: "small",
        description: "BERT-Small, uncased: 4 layers, hidden size 512, 8 attention heads",
        layers: 4,
        hidden: 512,
        heads: 8,
        intermediate: 2048,
        vocabulary: 30522,
        ignore_case: true,
        files: published!(
            "google/bert_uncased_L-4_H-512_A-8",
            "606e4d55252882ac25ba1f1d1a182075830f5a90",
            "d23d8ad174f01740a714aa596f0951d1fd9084d0185a28fbf2a1c8f3b8731b2c",
            383,
            UNCASED_VOCABULARY_SHA256,
            231508,
            "9fe0546f62504df03a93b3431a873dac44b2328d91d137b522662962b3c2cf6a",
            115057195
        ),
    },
    BertModel {
        name: "large",
        description: "BERT-Large, uncased: 24 layers, hidden size 1024, 16 attention heads",
        layers: 24,
        hidden: 1024,
        heads: 16,
        intermediate: 4096,
        vocabulary: 30522,
        ignore_case: true,
        files: published!(
            "google-bert/bert-large-uncased",
            "6da4b6a26a1877e173fca3225479512db81a5e5b",
            "f9a38c9ffa369f288c3206d0bf352dfed11d7bdee93aa5b2de6d7fdc7bff7871",
            571,
            UNCASED_VOCABULARY_SHA256,
            231508,
            "95d8c4223c803edaae6af2a45ef01e28c715613550ce64f82e182692807e2b64",
            1340711929
        ),
    },
    BertModel {
        name: "multilingual",
        description:
            "BERT-Base Multilingual, cased: 12 layers, hidden size 768, 12 attention heads",
        layers: 12,
        hidden: 768,
        heads: 12,
        intermediate: 3072,
        vocabulary: 119547,
        ignore_case: false,
        files: published!(
            "google-bert/bert-base-multilingual-cased",
            "3f076fdb1ab68d5b2880cb87a0886f315b8146f8",
            "4d10c2021c6b5fbe8b70698abc6ccc6691dc28d1bae9732f7fa1087782feba7e",
            625,
            "fe0fda7c425b48c516fc8f160d594c8022a0808447475c1a7c6d6479763f310c",
            995526,
            "ebee9a143c50f975a7d5074642150011e112a65d8362dd6b6b84867ee689f2ad",
            711905363
        ),
    },
];

pub fn bert_model(name: &str) -> Option<&'static BertModel> {
    BERT_MODELS
        .iter()
        .find(|model| model.name.eq_ignore_ascii_case(name))
}

/// Environment variable that relocates every installed pretrained model.
pub const MODEL_DIR_VARIABLE: &str = "RUNMAT_MODEL_DIR";

/// Folder that holds installed pretrained models: `RUNMAT_MODEL_DIR` when
/// set, otherwise `runmat/models` in the user's data folder. In the browser
/// the folder is `/runmat/models` in the session filesystem.
pub fn model_root() -> PathBuf {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Some(dir) = std::env::var_os(MODEL_DIR_VARIABLE).filter(|dir| !dir.is_empty()) {
            return PathBuf::from(dir);
        }
        if let Some(data) = dirs::data_dir() {
            return data.join("runmat").join("models");
        }
    }
    PathBuf::from("/runmat/models")
}

/// Folder of one installed BERT model.
pub fn bert_model_dir(root: &Path, model: &BertModel) -> PathBuf {
    root.join("bert").join(model.name)
}

/// What a complete install contains, as read back from its folder.
pub struct InstalledBert {
    pub(crate) tokenizer: Tokenizer,
    pub(crate) arrays: std::collections::BTreeMap<String, StoredArray>,
    pub weights: Vec<u8>,
    pub max_positions: usize,
    pub segment_types: usize,
}

impl InstalledBert {
    /// Number of parameter arrays read from the weights file.
    pub fn parameter_count(&self) -> usize {
        self.arrays.len()
    }

    /// Number of entries in the vocabulary.
    pub fn vocabulary_size(&self) -> usize {
        self.tokenizer.vocabulary.len()
    }
}

/// Read and check an installed model from file contents: the configuration
/// must match the model's published shape, the vocabulary must have the
/// published size and the special tokens, and every parameter the network
/// uses must be present with its expected shape.
pub fn admit_bert_files(
    model: &BertModel,
    config: &[u8],
    vocabulary: &[u8],
    weights: Vec<u8>,
) -> Result<InstalledBert, String> {
    let config: serde_json::Value = serde_json::from_slice(config)
        .map_err(|err| format!("{CONFIG_FILE} is not valid JSON: {err}"))?;
    let field = |name: &str| {
        config
            .get(name)
            .and_then(serde_json::Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| format!("{CONFIG_FILE} has no integer {name}"))
    };
    for (name, expected) in [
        ("num_hidden_layers", model.layers),
        ("hidden_size", model.hidden),
        ("num_attention_heads", model.heads),
        ("intermediate_size", model.intermediate),
        ("vocab_size", model.vocabulary),
    ] {
        let found = field(name)?;
        if found != expected {
            return Err(format!(
                "{CONFIG_FILE} has {name} {found}; the {} model has {expected}",
                model.name
            ));
        }
    }
    let max_positions = field("max_position_embeddings")?;
    let segment_types = field("type_vocab_size")?;
    let text = std::str::from_utf8(vocabulary)
        .map_err(|_| format!("{VOCABULARY_FILE} is not UTF-8 text"))?;
    let entries: Vec<String> = text
        .lines()
        .map(|line| line.trim_end_matches('\r').to_string())
        .collect();
    if entries.len() != model.vocabulary {
        return Err(format!(
            "{VOCABULARY_FILE} has {} entries; the {} model has {}",
            entries.len(),
            model.name,
            model.vocabulary
        ));
    }
    let tokenizer = Tokenizer::new(
        entries,
        model.ignore_case,
        model.ignore_case,
        max_positions,
        SpecialTokens::default(),
    )
    .map_err(|err| format!("{VOCABULARY_FILE}: {err}"))?;
    let arrays = read_arrays(&weights).map_err(|err| format!("{WEIGHTS_FILE}: {err}"))?;
    let arrays = strip_prefix(arrays);
    for (key, shape) in expected_parameters(model, max_positions, segment_types) {
        match arrays.get(&key) {
            Some(array) if array.shape == shape => {}
            Some(array) => {
                return Err(format!(
                    "{WEIGHTS_FILE}: {key} has shape {:?}; expected {shape:?}",
                    array.shape
                ))
            }
            None => return Err(format!("{WEIGHTS_FILE}: missing parameter {key}")),
        }
    }
    Ok(InstalledBert {
        tokenizer,
        arrays,
        weights,
        max_positions,
        segment_types,
    })
}

/// Some files nest the encoder under a top-level `bert` map.
fn strip_prefix(
    arrays: std::collections::BTreeMap<String, StoredArray>,
) -> std::collections::BTreeMap<String, StoredArray> {
    if arrays.contains_key("embeddings/word_embeddings/embedding") {
        return arrays;
    }
    arrays
        .into_iter()
        .filter_map(|(key, array)| {
            key.strip_prefix("bert/")
                .map(|key| (key.to_string(), array))
        })
        .collect()
}

/// Every parameter the encoder uses, with its stored shape.
pub(crate) fn expected_parameters(
    model: &BertModel,
    max_positions: usize,
    segment_types: usize,
) -> Vec<(String, Vec<usize>)> {
    let h = model.hidden;
    let mut out = vec![
        (
            "embeddings/word_embeddings/embedding".to_string(),
            vec![model.vocabulary, h],
        ),
        (
            "embeddings/position_embeddings/embedding".to_string(),
            vec![max_positions, h],
        ),
        (
            "embeddings/token_type_embeddings/embedding".to_string(),
            vec![segment_types, h],
        ),
        ("embeddings/LayerNorm/scale".to_string(), vec![h]),
        ("embeddings/LayerNorm/bias".to_string(), vec![h]),
    ];
    for layer in 0..model.layers {
        let p = format!("encoder/layer/{layer}");
        for (name, shape) in [
            ("attention/self/query/kernel", vec![h, h]),
            ("attention/self/query/bias", vec![h]),
            ("attention/self/key/kernel", vec![h, h]),
            ("attention/self/key/bias", vec![h]),
            ("attention/self/value/kernel", vec![h, h]),
            ("attention/self/value/bias", vec![h]),
            ("attention/output/dense/kernel", vec![h, h]),
            ("attention/output/dense/bias", vec![h]),
            ("attention/output/LayerNorm/scale", vec![h]),
            ("attention/output/LayerNorm/bias", vec![h]),
            ("intermediate/dense/kernel", vec![h, model.intermediate]),
            ("intermediate/dense/bias", vec![model.intermediate]),
            ("output/dense/kernel", vec![model.intermediate, h]),
            ("output/dense/bias", vec![h]),
            ("output/LayerNorm/scale", vec![h]),
            ("output/LayerNorm/bias", vec![h]),
        ] {
            out.push((format!("{p}/{name}"), shape));
        }
    }
    out
}

/// The `squeezenet` pretrained image classifier (SqueezeNet v1.1): the
/// authors' Caffe release (github.com/forresti/SqueezeNet, BSD-2-Clause) at a
/// pinned commit, plus the ImageNet class list from the ONNX model zoo
/// (github.com/onnx/models, Apache-2.0). `runmat models install squeezenet`
/// downloads and verifies these files; RunMat never bundles them.
pub mod squeezenet {
    use super::PublishedFile;
    use std::path::{Path, PathBuf};

    pub const DEPLOYMENT_FILE: &str = "deploy.prototxt";
    pub const WEIGHTS_FILE: &str = "squeezenet_v1.1.caffemodel";
    pub const CLASSES_FILE: &str = "synset.txt";

    #[cfg(test)]
    const SOURCE: &str = "https://raw.githubusercontent.com/forresti/SqueezeNet/51147dc0681638c28aad593b9e923f3500117125/SqueezeNet_v1.1/";

    pub const FILES: [PublishedFile; 3] = [
        PublishedFile {
            name: DEPLOYMENT_FILE,
            url: "https://raw.githubusercontent.com/forresti/SqueezeNet/51147dc0681638c28aad593b9e923f3500117125/SqueezeNet_v1.1/deploy.prototxt",
            sha256: "d041bfb2ab4b32fda4ff6c6966684132f2924e329916aa5bfe9285c6b23e3d1c",
            bytes: 9_678,
        },
        PublishedFile {
            name: WEIGHTS_FILE,
            url: "https://raw.githubusercontent.com/forresti/SqueezeNet/51147dc0681638c28aad593b9e923f3500117125/SqueezeNet_v1.1/squeezenet_v1.1.caffemodel",
            sha256: "72b912ace512e8621f8ff168a7d72af55910d3c7c9445af8dfbff4c2ee960142",
            bytes: 4_950_080,
        },
        PublishedFile {
            name: CLASSES_FILE,
            url: "https://raw.githubusercontent.com/onnx/models/4c46cd00fbdb7cd30b6c1c17ab54f2e1f4f7b177/validated/vision/classification/synset.txt",
            sha256: "acf75ef0abe89694b19056e0796401068b459c457baa30335f240c7692857355",
            bytes: 31_675,
        },
    ];

    /// The network input: 227-by-227 RGB images.
    pub const INPUT_SIZE: [usize; 3] = [227, 227, 3];

    /// Per-channel training mean in RGB order. The authors' train_val.prototxt
    /// subtracts mean_value 104, 117, 123 in Caffe's BGR order.
    pub const MEAN_RGB: [f64; 3] = [123.0, 117.0, 104.0];

    pub const CLASS_COUNT: usize = 1000;

    /// Folder of the installed files.
    pub fn model_dir(root: &Path) -> PathBuf {
        root.join("squeezenet")
    }

    /// Class names in score order: the first name of each synset line
    /// (`n07720875 bell pepper` -> "bell pepper"). Two synsets share a first
    /// name ("crane" the bird and the machine; "maillot" twice); a repeated
    /// name gets its second synonym in parentheses, "crane (n03126707)" when
    /// there is none, so every class stays distinct.
    pub fn class_names(text: &str) -> Result<Vec<String>, String> {
        let mut names = Vec::with_capacity(CLASS_COUNT);
        let mut seen = std::collections::BTreeSet::new();
        for line in text.lines().filter(|line| !line.trim().is_empty()) {
            let (id, description) = line
                .split_once(' ')
                .ok_or_else(|| format!("synset line without a description: {line}"))?;
            let mut synonyms = description.split(',').map(str::trim);
            let first = synonyms.next().unwrap_or_default().to_string();
            let name = if seen.contains(&first) {
                match synonyms.next().filter(|s| !s.is_empty()) {
                    Some(second) => format!("{first} ({second})"),
                    None => format!("{first} ({id})"),
                }
            } else {
                first
            };
            if !seen.insert(name.clone()) {
                return Err(format!("duplicate class name {name}"));
            }
            names.push(name);
        }
        if names.len() != CLASS_COUNT {
            return Err(format!(
                "{CLASSES_FILE} lists {} classes; squeezenet has {CLASS_COUNT}",
                names.len()
            ));
        }
        Ok(names)
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn files_are_pinned_and_class_names_stay_distinct() {
            for file in &super::FILES {
                assert!(file.url.starts_with("https://") && file.url.ends_with(file.name));
                assert_eq!(file.sha256.len(), 64);
            }
            assert!(super::FILES[..2]
                .iter()
                .all(|f| f.url.starts_with(super::SOURCE)));
            let mut text = String::from("n02012849 crane\nn03126707 crane\n");
            text.push_str("n03710637 maillot\nn03710721 maillot, tank suit\n");
            for index in 4..super::CLASS_COUNT {
                text.push_str(&format!("n{index:08} class {index}, other\n"));
            }
            let names = super::class_names(&text).unwrap();
            assert_eq!(
                names[..4],
                [
                    "crane",
                    "crane (n03126707)",
                    "maillot",
                    "maillot (tank suit)"
                ]
            );
            assert_eq!(names[4], "class 4");
            assert!(super::class_names("n1 a\n").is_err());
        }
    }
}
