//! Settings and credentials for remote locations.
//!
//! Values come from environment variables, under the names MATLAB documents
//! in "Work with Remote Data"
//! (https://www.mathworks.com/help/matlab/import_export/work-with-remote-data.html)
//! plus the storage providers' standard names for what that page does not
//! cover (custom endpoints, `gs://`). A host can set values in
//! an override map (for example from a credential vault or a sign-in), which
//! takes precedence over the process environment.
//!
//! | Scheme | Variables |
//! |---|---|
//! | `s3://` | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_DEFAULT_REGION` (or `AWS_REGION`), `AWS_ENDPOINT_URL_S3` / `AWS_ENDPOINT_URL` |
//! | `wasbs://` | `MW_WASB_SAS_TOKEN` or `MW_WASB_SECRET_KEY`; also `AZURE_STORAGE_SAS_TOKEN`, `AZURE_STORAGE_KEY`, `AZURE_STORAGE_CONNECTION_STRING`, `AZURE_STORAGE_BLOB_ENDPOINT` |
//! | `gs://` | `GOOGLE_APPLICATION_CREDENTIALS`, `STORAGE_EMULATOR_HOST` |
//! | `hdfs://` | `HADOOP_CONF_DIR`, `MATLAB_HADOOP_INSTALL`, `HADOOP_PREFIX`, `HADOOP_HOME` (for the default name node); in the browser `RUNMAT_WEBHDFS_URL` and `HADOOP_USER_NAME` |
//! | `http(s)://` | none (internet locations are read anonymously); S3 and Azure Blob object URLs use the `s3://` and `wasbs://` settings |
//! | `runmat-server://` | `RUNMAT_SERVER_URL`, `RUNMAT_API_KEY` |
//!
//! A session whose `setenv` keeps its own environment installs a
//! [`set_setting_source`] reader, so `setenv("AWS_ACCESS_KEY_ID", ...)` in
//! a program applies to the following file calls on that thread.
//!
//! Without credentials, a location is read anonymously (public buckets and
//! containers).

use once_cell::sync::Lazy;
use std::collections::HashMap;
use std::sync::RwLock;

type SettingSource = dyn Fn(&str) -> Option<String> + Send + Sync;

static SOURCE: Lazy<RwLock<Option<std::sync::Arc<SettingSource>>>> =
    Lazy::new(|| RwLock::new(None));

/// Install the reader of the session environment. It is consulted after the
/// host overrides and replaces the process environment lookup; it returns
/// `None` for a variable that is unset in the session.
pub fn set_setting_source(source: Option<std::sync::Arc<SettingSource>>) {
    *SOURCE.write().expect("remote settings poisoned") = source;
}

static OVERRIDES: Lazy<RwLock<HashMap<String, String>>> = Lazy::new(|| RwLock::new(HashMap::new()));

/// Set (or with `None`, clear) a host-provided setting. It takes precedence
/// over the environment variable of the same name.
pub fn set_remote_setting(name: &str, value: Option<String>) {
    let mut map = OVERRIDES.write().expect("remote settings poisoned");
    match value {
        Some(value) => {
            map.insert(name.to_string(), value);
        }
        None => {
            map.remove(name);
        }
    }
}

/// The value of a setting: the host override, else the environment variable.
/// Empty values count as unset.
pub fn setting(name: &str) -> Option<String> {
    if let Some(value) = OVERRIDES
        .read()
        .expect("remote settings poisoned")
        .get(name)
    {
        return (!value.is_empty()).then(|| value.clone());
    }
    let source = SOURCE.read().expect("remote settings poisoned").clone();
    if let Some(source) = source {
        // The session environment is the whole environment of the run: a
        // variable it lacks (for example after unsetenv) is unset.
        return source(name).filter(|value| !value.is_empty());
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::env::var(name).ok().filter(|value| !value.is_empty())
    }
    #[cfg(target_arch = "wasm32")]
    {
        None
    }
}

/// The first set value among `names`.
pub fn first_setting(names: &[&str]) -> Option<String> {
    names.iter().find_map(|name| setting(name))
}
