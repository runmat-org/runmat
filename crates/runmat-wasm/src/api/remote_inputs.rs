//! Remote storage settings and remote run inputs for the browser runtime.

use wasm_bindgen::prelude::*;

use super::session::RunMatWasm;
use crate::wire::errors::js_error;

/// `{ serverUrl, token, projectId, azureSasToken, webhdfsUrl, hadoopUserName }`:
/// the signed-in session's
/// RunMat server and token, used by `runmat-server://org/project/...`
/// locations (`RUNMAT_SERVER_URL`, `RUNMAT_API_KEY`); the open project, whose
/// organization's storage connections sign `s3://` and `gs://` requests
/// (`RUNMAT_STORAGE_PROJECT`); and a SAS token for `wasbs://`
/// (`AZURE_STORAGE_SAS_TOKEN`); the WebHDFS address and user for `hdfs://`
/// (`RUNMAT_WEBHDFS_URL`, `HADOOP_USER_NAME`; without an address,
/// `hdfs://host/path` uses `http://host:9870`). A missing or empty field
/// clears its setting.
/// `setenv` in a program overrides none of these: host settings come first.
#[cfg(target_arch = "wasm32")]
pub(crate) fn apply_remote_locations(remote: &JsValue) {
    use runmat_filesystem::remote_location::credentials::set_remote_setting;
    let text = |key: &str| {
        if remote.is_null() || remote.is_undefined() {
            return None;
        }
        js_sys::Reflect::get(remote, &JsValue::from_str(key))
            .ok()
            .and_then(|value| value.as_string())
            .filter(|value| !value.is_empty())
    };
    set_remote_setting("RUNMAT_SERVER_URL", text("serverUrl"));
    set_remote_setting("RUNMAT_API_KEY", text("token"));
    set_remote_setting("RUNMAT_STORAGE_PROJECT", text("projectId"));
    set_remote_setting("AZURE_STORAGE_SAS_TOKEN", text("azureSasToken"));
    set_remote_setting("RUNMAT_WEBHDFS_URL", text("webhdfsUrl"));
    set_remote_setting("HADOOP_USER_NAME", text("hadoopUserName"));
}

#[wasm_bindgen]
impl RunMatWasm {
    /// Replaces the remote storage settings that `initRunMat` took from
    /// `remoteLocations`, for example after the open project or the access
    /// token changes. `null` clears them.
    #[wasm_bindgen(js_name = setRemoteLocations)]
    pub fn set_remote_locations_js(&self, remote: JsValue) -> Result<(), JsValue> {
        self.ensure_not_disposed()?;
        #[cfg(target_arch = "wasm32")]
        apply_remote_locations(&remote);
        #[cfg(not(target_arch = "wasm32"))]
        let _ = remote;
        Ok(())
    }

    /// The objects that remote input `locations` name (`s3://`, `gs://`,
    /// `wasbs://`, `hdfs://`, `runmat-server://`; folders and `*`/`?`
    /// wildcards), each pinned to its current version, as input manifest
    /// entries `{ path, content: { kind: "file", versionId, size } }`.
    /// Rejects with the failing location's text.
    #[wasm_bindgen(js_name = remoteInputEntries)]
    pub async fn remote_input_entries_js(&self, locations: JsValue) -> Result<JsValue, JsValue> {
        self.ensure_not_disposed()?;
        let locations: Vec<String> = serde_wasm_bindgen::from_value(locations).map_err(|err| {
            js_error(&format!(
                "remoteInputEntries takes an array of strings: {err}"
            ))
        })?;
        let entries = runmat_filesystem::pinned::remote_inputs(&locations)
            .await
            .map_err(|err| js_error(&err.to_string()))?;
        serde_wasm_bindgen::to_value(&entries)
            .map_err(|err| js_error(&format!("remoteInputEntries serialization failed: {err}")))
    }
}
