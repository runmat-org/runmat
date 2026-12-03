//! `runmat models install|list`: pretrained model files that RunMat never
//! bundles. Each file is downloaded from the publisher at a pinned revision
//! (or copied from a folder with `--from`), checked against its published
//! SHA-256 digest and length, and moved into place only after it verifies.

use anyhow::{bail, Context, Result};
use runmat_runtime::builtins::strings::text_analytics::bert::pretrained::{
    admit_bert_files, bert_model, bert_model_dir, model_root, squeezenet, BertModel, PublishedFile,
    BERT_MODELS, CONFIG_FILE, MODEL_DIR_VARIABLE, VOCABULARY_FILE, WEIGHTS_FILE,
};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::Path;
use std::time::Duration;

use crate::cli::ModelsCommand;

pub async fn run(command: ModelsCommand, offline: bool) -> Result<()> {
    tokio::task::spawn_blocking(move || match command {
        ModelsCommand::List => list(&model_root()),
        ModelsCommand::Install {
            family,
            model,
            from,
            force,
        } => {
            if family.eq_ignore_ascii_case("squeezenet") {
                if offline && from.is_none() {
                    bail!("offline mode cannot download models; pass --from DIR with the downloaded files");
                }
                return install_squeezenet(&model_root(), from.as_deref(), force);
            }
            if !family.eq_ignore_ascii_case("bert") {
                bail!(
                    "unknown model family \"{family}\"; the available families are bert and squeezenet"
                );
            }
            let models: Vec<&BertModel> = if model.eq_ignore_ascii_case("all") {
                BERT_MODELS.iter().collect()
            } else {
                vec![bert_model(&model).with_context(|| {
                    format!(
                        "unknown BERT model \"{model}\"; choose one of {} or all",
                        names()
                    )
                })?]
            };
            if offline && from.is_none() {
                bail!("offline mode cannot download models; pass --from DIR with the downloaded files");
            }
            let root = model_root();
            for model in models {
                install(&root, model, from.as_deref(), force)?;
            }
            Ok(())
        }
    })
    .await
    .context("model installer task failed")?
}

fn names() -> String {
    BERT_MODELS
        .iter()
        .map(|model| model.name)
        .collect::<Vec<_>>()
        .join(", ")
}

fn list(root: &Path) -> Result<()> {
    println!("Pretrained models in {}", root.display());
    println!("(set {MODEL_DIR_VARIABLE} to use another folder)");
    for model in &BERT_MODELS {
        let dir = bert_model_dir(root, model);
        let installed = model
            .files
            .iter()
            .all(|file| file_matches_length(&dir.join(file.name), file));
        let size: u64 = model.files.iter().map(|file| file.bytes).sum();
        println!(
            "  bert {:<13} {:>9.1} MB  {}  {}",
            model.name,
            size as f64 / 1e6,
            if installed {
                "installed"
            } else {
                "not installed"
            },
            model.description
        );
    }
    let dir = squeezenet::model_dir(root);
    let installed = squeezenet::FILES
        .iter()
        .all(|file| file_matches_length(&dir.join(file.name), file));
    let size: u64 = squeezenet::FILES.iter().map(|file| file.bytes).sum();
    println!(
        "  squeezenet         {:>9.1} MB  {}  SqueezeNet v1.1 ImageNet classifier (227x227 RGB)",
        size as f64 / 1e6,
        if installed {
            "installed"
        } else {
            "not installed"
        },
    );
    Ok(())
}

fn file_matches_length(path: &Path, file: &PublishedFile) -> bool {
    std::fs::metadata(path).is_ok_and(|meta| meta.len() == file.bytes)
}

/// Fetch (or copy) each file, verify it and move it into `dir`.
fn install_files(
    dir: &Path,
    files: &[PublishedFile],
    from: Option<&Path>,
    force: bool,
) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    for file in files {
        let target = dir.join(file.name);
        if !force && file_matches_length(&target, file) && digest_of(&target)? == file.sha256 {
            continue;
        }
        let partial = dir.join(format!("{}.partial", file.name));
        let result = match from {
            Some(source) => copy_verified(&source.join(file.name), &partial, file),
            None => download_verified(file, &partial),
        };
        if let Err(error) = result {
            let _ = std::fs::remove_file(&partial);
            return Err(error);
        }
        std::fs::rename(&partial, &target)
            .with_context(|| format!("move {} into place", target.display()))?;
    }
    Ok(())
}

fn install_squeezenet(root: &Path, from: Option<&Path>, force: bool) -> Result<()> {
    let dir = squeezenet::model_dir(root);
    install_files(&dir, &squeezenet::FILES, from, force)?;
    let classes = std::fs::read_to_string(dir.join(squeezenet::CLASSES_FILE))
        .with_context(|| format!("read {}", squeezenet::CLASSES_FILE))?;
    let names = squeezenet::class_names(&classes)
        .map_err(|error| anyhow::anyhow!("the installed squeezenet is not usable: {error}"))?;
    eprintln!(
        "Installed squeezenet (SqueezeNet v1.1, {} classes) in {}",
        names.len(),
        dir.display()
    );
    Ok(())
}

fn install(root: &Path, model: &BertModel, from: Option<&Path>, force: bool) -> Result<()> {
    let dir = bert_model_dir(root, model);
    install_files(&dir, &model.files, from, force)?;
    let read = |name: &str| {
        std::fs::read(dir.join(name)).with_context(|| format!("read {}", dir.join(name).display()))
    };
    let installed = admit_bert_files(
        model,
        &read(CONFIG_FILE)?,
        &read(VOCABULARY_FILE)?,
        read(WEIGHTS_FILE)?,
    )
    .map_err(|error| {
        anyhow::anyhow!("the installed {} model is not usable: {error}", model.name)
    })?;
    eprintln!(
        "Installed BERT model \"{}\" ({}; {} parameter arrays, vocabulary of {}) in {}",
        model.name,
        model.description,
        installed.parameter_count(),
        installed.vocabulary_size(),
        dir.display()
    );
    Ok(())
}

fn digest_of(path: &Path) -> Result<String> {
    let mut reader =
        std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let n = reader.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Stream `reader` into `partial`, refusing more than the published length,
/// then check the length and digest.
fn write_verified(reader: impl Read, partial: &Path, file: &PublishedFile) -> Result<()> {
    let mut reader = reader.take(file.bytes + 1);
    let mut out =
        std::fs::File::create(partial).with_context(|| format!("create {}", partial.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        let n = reader.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        total += n as u64;
        hasher.update(&buffer[..n]);
        out.write_all(&buffer[..n])?;
    }
    out.sync_all()?;
    if total != file.bytes {
        bail!(
            "{} has {total} bytes; the published file has {}",
            file.name,
            file.bytes
        );
    }
    let digest = hex::encode(hasher.finalize());
    if digest != file.sha256 {
        bail!(
            "{} has SHA-256 {digest}; the published digest is {}",
            file.name,
            file.sha256
        );
    }
    Ok(())
}

fn copy_verified(source: &Path, partial: &Path, file: &PublishedFile) -> Result<()> {
    let reader =
        std::fs::File::open(source).with_context(|| format!("open {}", source.display()))?;
    write_verified(reader, partial, file).with_context(|| format!("verify {}", source.display()))
}

fn download_verified(file: &PublishedFile, partial: &Path) -> Result<()> {
    eprintln!(
        "Downloading {} ({:.1} MB) from {}",
        file.name,
        file.bytes as f64 / 1e6,
        file.url
    );
    let response = ureq::AgentBuilder::new()
        .https_only(true)
        .timeout_connect(Duration::from_secs(30))
        .timeout_read(Duration::from_secs(120))
        .build()
        .get(file.url)
        .call()
        .with_context(|| format!("download {}", file.url))?;
    write_verified(response.into_reader(), partial, file)
        .with_context(|| format!("verify the download of {}", file.url))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: PublishedFile = PublishedFile {
        name: "vocab.txt",
        url: "",
        // SHA-256 of "abc".
        sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        bytes: 3,
    };

    #[test]
    fn model_files_are_kept_only_when_length_and_digest_match() {
        let dir = tempfile::tempdir().unwrap();
        let partial = dir.path().join("vocab.txt.partial");
        write_verified(&b"abc"[..], &partial, &FILE).unwrap();
        assert_eq!(std::fs::read(&partial).unwrap(), b"abc");
        let error = write_verified(&b"abd"[..], &partial, &FILE).unwrap_err();
        assert!(format!("{error:#}").contains("SHA-256"), "{error:#}");
        let error = write_verified(&b"abcd"[..], &partial, &FILE).unwrap_err();
        assert!(format!("{error:#}").contains("4 bytes"), "{error:#}");
    }

    #[test]
    fn every_published_model_pins_a_revision_and_digests() {
        for model in &BERT_MODELS {
            for file in &model.files {
                assert_eq!(file.sha256.len(), 64, "{} {}", model.name, file.name);
                assert!(file.url.starts_with("https://") && file.url.contains("/resolve/"));
                assert!(file.url.ends_with(file.name));
                assert!(file.bytes > 0);
            }
        }
    }

    #[test]
    fn squeezenet_files_pin_a_commit_and_digests() {
        for file in &squeezenet::FILES {
            assert_eq!(file.sha256.len(), 64, "{}", file.name);
            assert!(file.url.starts_with("https://raw.githubusercontent.com/"));
            assert!(file.url.ends_with(file.name), "{}", file.url);
            // A 40-hex commit, not a branch name, in the raw URL.
            assert!(
                file.url
                    .split('/')
                    .any(|part| part.len() == 40 && part.bytes().all(|b| b.is_ascii_hexdigit())),
                "{}",
                file.url
            );
            assert!(file.bytes > 0);
        }
    }
}
