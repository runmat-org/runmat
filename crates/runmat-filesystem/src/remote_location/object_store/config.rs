//! Storage settings per scheme, resolved from the documented variables.

use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use opendal::{services, Operator};

use crate::remote_location::credentials::{first_setting, setting};
use crate::remote_location::{RemoteLocation, RemoteScheme};

/// Resolved settings for one bucket, container, file system or name node.
/// Equal settings share one provider.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StoreConfig {
    scheme: RemoteScheme,
    authority: String,
    options: Vec<(&'static str, String)>,
}

impl StoreConfig {
    pub fn resolve(location: &RemoteLocation) -> io::Result<Self> {
        let mut options = Vec::new();
        let mut put = |name: &'static str, value: Option<String>| {
            if let Some(value) = value {
                options.push((name, value));
            }
        };
        match location.scheme {
            RemoteScheme::S3 => {
                put("access_key_id", setting("AWS_ACCESS_KEY_ID"));
                put("secret_access_key", setting("AWS_SECRET_ACCESS_KEY"));
                put("session_token", setting("AWS_SESSION_TOKEN"));
                put(
                    "region",
                    first_setting(&["AWS_DEFAULT_REGION", "AWS_REGION"])
                        .or_else(|| crate::remote_location::web::s3_url_region(&location.authority))
                        .or_else(|| Some("us-east-1".to_string())),
                );
                put(
                    "endpoint",
                    first_setting(&["AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL"]),
                );
            }
            RemoteScheme::Gs => {
                put("credential_path", setting("GOOGLE_APPLICATION_CREDENTIALS"));
                put(
                    "endpoint",
                    setting("STORAGE_EMULATOR_HOST").map(|host| {
                        if host.contains("://") {
                            host
                        } else {
                            format!("http://{host}")
                        }
                    }),
                );
            }
            RemoteScheme::Wasbs { secure } => {
                put(
                    "sas_token",
                    first_setting(&["MW_WASB_SAS_TOKEN", "AZURE_STORAGE_SAS_TOKEN"]),
                );
                put(
                    "account_key",
                    first_setting(&["MW_WASB_SECRET_KEY", "AZURE_STORAGE_KEY"]),
                );
                put(
                    "connection_string",
                    setting("AZURE_STORAGE_CONNECTION_STRING"),
                );
                put("endpoint", setting("AZURE_STORAGE_BLOB_ENDPOINT"));
                if !secure {
                    options.push(("insecure", "true".into()));
                }
            }
            RemoteScheme::Hdfs => {
                let name_node = if location.authority.is_empty() {
                    default_name_node().ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::NotFound,
                            format!(
                                "'{location}' names the default HDFS name node, but no HDFS \
configuration sets fs.defaultFS; set HADOOP_CONF_DIR, MATLAB_HADOOP_INSTALL, HADOOP_PREFIX or \
HADOOP_HOME, or write the host as hdfs://host:port/path"
                            ),
                        )
                    })?
                } else {
                    format!("hdfs://{}", location.authority)
                };
                options.push(("name_node", name_node));
            }
            RemoteScheme::Web { secure } => {
                let scheme = if secure { "https" } else { "http" };
                options.push(("endpoint", format!("{scheme}://{}", location.authority)));
            }
            RemoteScheme::RunmatServer => unreachable!("server projects use their own provider"),
        }
        Ok(Self {
            scheme: location.scheme,
            authority: location.authority.clone(),
            options,
        })
    }

    fn option(&self, name: &str) -> Option<&str> {
        self.options
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value.as_str())
    }

    pub(super) fn operator(&self) -> io::Result<Operator> {
        let map = |err: opendal::Error| config_error(self, err);
        let operator = match self.scheme {
            RemoteScheme::S3 => {
                let mut builder = services::S3::default()
                    .bucket(&self.authority)
                    .disable_config_load()
                    .disable_ec2_metadata();
                if let Some(region) = self.option("region") {
                    builder = builder.region(region);
                }
                if let Some(endpoint) = self.option("endpoint") {
                    builder = builder.endpoint(endpoint);
                }
                match (
                    self.option("access_key_id"),
                    self.option("secret_access_key"),
                ) {
                    (Some(id), Some(secret)) => {
                        builder = builder.access_key_id(id).secret_access_key(secret);
                        if let Some(token) = self.option("session_token") {
                            builder = builder.session_token(token);
                        }
                    }
                    _ => builder = builder.skip_signature(),
                }
                Operator::new(builder).map_err(map)?.finish()
            }
            RemoteScheme::Gs => {
                let mut builder = services::Gcs::default()
                    .bucket(&self.authority)
                    .disable_vm_metadata()
                    .disable_config_load();
                if let Some(endpoint) = self.option("endpoint") {
                    builder = builder.endpoint(endpoint);
                }
                match self.option("credential_path") {
                    Some(path) => builder = builder.credential_path(path),
                    None => builder = builder.skip_signature(),
                }
                Operator::new(builder).map_err(map)?.finish()
            }
            RemoteScheme::Wasbs { secure } => {
                let (container, account_host) = self
                    .authority
                    .split_once('@')
                    .expect("validated container@account");
                let (account, host) = match account_host.split_once('.') {
                    Some((account, _)) => (account, account_host.to_string()),
                    None => (
                        account_host,
                        format!("{account_host}.blob.core.windows.net"),
                    ),
                };
                let mut builder = match self.option("connection_string") {
                    Some(text) => services::Azblob::from_connection_string(text).map_err(map)?,
                    None => services::Azblob::default(),
                };
                builder = builder.container(container).account_name(account);
                let endpoint = match self.option("endpoint") {
                    Some(endpoint) => Some(endpoint.to_string()),
                    None if self.option("connection_string").is_some() => None,
                    None => Some(format!(
                        "{}://{host}",
                        if secure { "https" } else { "http" }
                    )),
                };
                if let Some(endpoint) = endpoint {
                    builder = builder.endpoint(&endpoint);
                }
                if let Some(token) = self.option("sas_token") {
                    builder = builder.sas_token(token.trim_start_matches('?'));
                } else if let Some(key) = self.option("account_key") {
                    builder = builder.account_key(key);
                } else if self.option("connection_string").is_none() {
                    builder = builder.skip_signature();
                }
                Operator::new(builder).map_err(map)?.finish()
            }
            RemoteScheme::Hdfs => {
                let builder = services::HdfsNative::default()
                    .name_node(self.option("name_node").expect("resolved name node"))
                    .root("/");
                Operator::new(builder).map_err(map)?.finish()
            }
            RemoteScheme::Web { .. } => {
                let builder = services::Http::default()
                    .endpoint(self.option("endpoint").expect("web endpoint"))
                    .root("/");
                Operator::new(builder).map_err(map)?.finish()
            }
            RemoteScheme::RunmatServer => unreachable!(),
        };
        Ok(operator
            .layer(opendal::layers::RetryLayer::new().with_max_times(4))
            .layer(
                opendal::layers::TimeoutLayer::new()
                    .with_timeout(Duration::from_secs(120))
                    .with_io_timeout(Duration::from_secs(120)),
            ))
    }
}

/// `fs.defaultFS` (or the older `fs.default.name`) from `core-site.xml` in the
/// Hadoop configuration folders MATLAB documents.
fn default_name_node() -> Option<String> {
    let mut folders = Vec::new();
    if let Some(dir) = setting("HADOOP_CONF_DIR") {
        folders.push(PathBuf::from(dir));
    }
    for name in ["MATLAB_HADOOP_INSTALL", "HADOOP_PREFIX", "HADOOP_HOME"] {
        if let Some(dir) = setting(name) {
            folders.push(Path::new(&dir).join("etc").join("hadoop"));
            folders.push(Path::new(&dir).join("conf"));
        }
    }
    folders.into_iter().find_map(|folder| {
        let text = std::fs::read_to_string(folder.join("core-site.xml")).ok()?;
        ["fs.defaultFS", "fs.default.name"]
            .iter()
            .find_map(|name| hadoop_property(&text, name))
    })
}

/// The `<value>` of the `<property>` whose `<name>` is `name`.
fn hadoop_property(xml: &str, name: &str) -> Option<String> {
    xml.split("<property>").skip(1).find_map(|property| {
        let tag = |tag: &str| {
            let start = property.find(&format!("<{tag}>"))? + tag.len() + 2;
            let end = property[start..].find(&format!("</{tag}>"))? + start;
            Some(property[start..end].trim().to_string())
        };
        (tag("name")? == name).then(|| tag("value")).flatten()
    })
}

fn config_error(config: &StoreConfig, err: opendal::Error) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!(
            "cannot configure {}://{}: {err}",
            config.scheme.as_str(),
            config.authority
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::hadoop_property;

    #[test]
    fn reads_default_fs_from_core_site() {
        let xml = "<configuration><property><name>dfs.x</name><value>1</value></property>\
<property>\n <name>fs.defaultFS</name>\n <value>hdfs://nn:8020</value></property></configuration>";
        assert_eq!(
            hadoop_property(xml, "fs.defaultFS").as_deref(),
            Some("hdfs://nn:8020")
        );
        assert_eq!(hadoop_property(xml, "fs.default.name"), None);
    }
}
