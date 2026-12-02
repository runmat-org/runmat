//! A JavaScript-host stage keeps its bytes private in this Wasm instance until
//! one host `writeFile` call publishes the complete payload.
//!
//! The host callback is the single commit point. Dropping the stage before
//! `publish` discards the private bytes without calling the host. The host
//! receives the whole payload in one call, so readers never observe a
//! destination that this stage wrote in pieces. A rejected or abandoned host
//! call cannot prove whether the host replaced the destination, so it reports
//! an indeterminate disposition.
use super::provider::JsFsProvider;
use crate::{FsPathNamespace, FsPublicationDisposition, FsPublicationFailure, FsStagedOutput};
use async_trait::async_trait;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};

pub(super) fn begin(
    provider: &JsFsProvider,
    destination: &Path,
) -> io::Result<Option<Box<dyn FsStagedOutput>>> {
    if !provider.funcs.supports_write() {
        return Ok(None);
    }
    if !FsPathNamespace::VirtualRooted.is_absolute(destination) {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "staged replacement requires an absolute destination",
        ));
    }
    Ok(Some(Box::new(JsStagedOutput {
        provider: JsFsProvider {
            funcs: provider.funcs.clone(),
        },
        destination: destination.to_path_buf(),
        bytes: Vec::new(),
    })))
}

struct JsStagedOutput {
    provider: JsFsProvider,
    destination: PathBuf,
    bytes: Vec<u8>,
}

#[async_trait(?Send)]
impl FsStagedOutput for JsStagedOutput {
    async fn write_chunk(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.bytes
            .try_reserve(bytes.len())
            .map_err(io::Error::other)?;
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    async fn flush_and_sync(&mut self) -> io::Result<()> {
        Ok(())
    }

    async fn publish(self: Box<Self>) -> Result<(), FsPublicationFailure> {
        self.provider
            .funcs
            .write_file_async(&self.destination, &self.bytes)
            .await
            .map_err(|source| {
                FsPublicationFailure::new(FsPublicationDisposition::Indeterminate, source)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FsProvider;
    use wasm_bindgen::JsValue;
    use wasm_bindgen_test::wasm_bindgen_test;

    fn host() -> (JsValue, JsFsProvider) {
        let bindings = js_sys::eval(
            r#"(function () {
                const files = new Map();
                return {
                    files,
                    readFile(path) {
                        if (!files.has(path)) throw new Error(`NotFound: ${path}`);
                        return files.get(path);
                    },
                    writeFile(path, data) {
                        if (path.endsWith('/refused')) throw new Error('PermissionDenied: refused');
                        files.set(path, new Uint8Array(data));
                    },
                    removeFile(path) { files.delete(path); },
                    metadata(path) { throw new Error(`NotFound: ${path}`); },
                    readDir() { return []; },
                };
            })()"#,
        )
        .expect("host bindings");
        let provider = JsFsProvider::new(&bindings).expect("JS provider");
        (bindings, provider)
    }

    fn stored(bindings: &JsValue, path: &str) -> Option<Vec<u8>> {
        let files = js_sys::Reflect::get(bindings, &"files".into()).expect("files map");
        let files: js_sys::Map = files.into();
        let value = files.get(&path.into());
        (!value.is_undefined()).then(|| js_sys::Uint8Array::new(&value).to_vec())
    }

    #[wasm_bindgen_test(async)]
    async fn stage_publishes_the_whole_payload_in_one_host_write() {
        let (bindings, provider) = host();
        let mut stage = provider
            .begin_staged_replace(Path::new("/out.bin"))
            .expect("begin")
            .expect("host with writeFile stages");
        stage.write_chunk(b"PAR1").await.expect("chunk");
        assert_eq!(stored(&bindings, "/out.bin"), None, "bytes stay private");
        stage.write_chunk(b"PAR1").await.expect("chunk");
        stage.flush_and_sync().await.expect("flush");
        stage.publish().await.expect("publish");
        assert_eq!(
            stored(&bindings, "/out.bin").as_deref(),
            Some(&b"PAR1PAR1"[..])
        );
    }

    #[wasm_bindgen_test(async)]
    async fn dropped_stage_never_reaches_the_host() {
        let (bindings, provider) = host();
        let mut stage = provider
            .begin_staged_replace(Path::new("/dropped.bin"))
            .expect("begin")
            .expect("stage");
        stage.write_chunk(b"abc").await.expect("chunk");
        drop(stage);
        assert_eq!(stored(&bindings, "/dropped.bin"), None);
    }

    #[wasm_bindgen_test(async)]
    async fn refused_host_write_is_indeterminate() {
        let (_bindings, provider) = host();
        let mut stage = provider
            .begin_staged_replace(Path::new("/dir/refused"))
            .expect("begin")
            .expect("stage");
        stage.write_chunk(b"abc").await.expect("chunk");
        let failure = stage.publish().await.expect_err("host refuses");
        assert_eq!(
            failure.disposition(),
            FsPublicationDisposition::Indeterminate
        );
    }

    #[wasm_bindgen_test]
    fn relative_destination_is_rejected() {
        let (_bindings, provider) = host();
        assert!(provider
            .begin_staged_replace(Path::new("relative.bin"))
            .is_err());
    }
}
