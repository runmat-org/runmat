//! `http(s)://` locations: object URLs of S3 and Azure Blob storage, which
//! map onto `s3://` and `wasbs://`, and internet locations (any other host),
//! which are read only.

use std::collections::HashMap;
use std::io;
use std::sync::RwLock;

use once_cell::sync::Lazy;

use super::{normalize_key, RemoteLocation, RemoteScheme};

/// Regions named by S3 object URLs, by bucket. A region setting
/// (`AWS_DEFAULT_REGION`, `AWS_REGION`) takes precedence.
static S3_REGIONS: Lazy<RwLock<HashMap<String, String>>> =
    Lazy::new(|| RwLock::new(HashMap::new()));

/// The region an S3 object URL named for `bucket`, if any. (The browser
/// transport has the RunMat server sign for the bucket's own region.)
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) fn s3_url_region(bucket: &str) -> Option<String> {
    S3_REGIONS
        .read()
        .expect("S3 URL regions poisoned")
        .get(bucket)
        .cloned()
}

fn invalid(text: &str, reason: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("invalid remote location '{text}': {reason}"),
    )
}

/// Parse `rest`, the text after `http:` or `https:`.
pub(super) fn parse(text: &str, rest: &str, secure: bool) -> io::Result<RemoteLocation> {
    let Some(after) = rest.strip_prefix("//") else {
        return Err(invalid(text, "expected '//' after the scheme"));
    };
    if text.contains(['?', '#', '\\', '\0']) {
        return Err(invalid(
            text,
            "query strings, fragments and '\\' are not allowed",
        ));
    }
    let (host, path) = match after.find('/') {
        Some(index) => (&after[..index], &after[index..]),
        None => (after, ""),
    };
    if host.is_empty() || host.contains('@') {
        return Err(invalid(text, "expected a host name"));
    }
    let host = host.to_ascii_lowercase();
    let key = normalize_key(path).map_err(|reason| invalid(text, reason))?;
    let name = host.split(':').next().unwrap_or_default();

    if let Some((account, _)) = name.split_once(".blob.core.") {
        // https://account.blob.core.windows.net/container/key
        if account.is_empty() || account.contains('.') {
            return Err(invalid(
                text,
                "expected https://account.blob.core.windows.net/container/path",
            ));
        }
        let (container, key) = split_first(&key);
        if container.is_empty() {
            return Err(invalid(text, "the container name is missing"));
        }
        return Ok(RemoteLocation {
            scheme: RemoteScheme::Wasbs { secure },
            authority: format!("{container}@{host}"),
            key: key.to_string(),
        });
    }

    if let Some(s3) = s3_host(name) {
        let (bucket, key) = match s3.bucket {
            Some(bucket) => (bucket.to_string(), key),
            None => {
                let (bucket, rest) = split_first(&key);
                (bucket.to_string(), rest.to_string())
            }
        };
        if bucket.is_empty() {
            return Err(invalid(text, "the bucket name is missing"));
        }
        if let Some(region) = s3.region {
            S3_REGIONS
                .write()
                .expect("S3 URL regions poisoned")
                .insert(bucket.clone(), region.to_string());
        }
        return Ok(RemoteLocation {
            scheme: RemoteScheme::S3,
            authority: bucket,
            key,
        });
    }

    Ok(RemoteLocation {
        scheme: RemoteScheme::Web { secure },
        authority: host,
        key,
    })
}

fn split_first(key: &str) -> (&str, &str) {
    key.split_once('/').unwrap_or((key, ""))
}

struct S3Host<'a> {
    /// The bucket of a virtual-host URL; `None` for a path-style URL.
    bucket: Option<&'a str>,
    region: Option<&'a str>,
}

/// Recognise an S3 endpoint host name (`*.amazonaws.com`,
/// `*.amazonaws.com.cn`). The labels before the suffix are
/// `[bucket.]s3[.dualstack][.region]` or `[bucket.]s3-region`.
fn s3_host(name: &str) -> Option<S3Host<'_>> {
    let stem = name
        .strip_suffix(".amazonaws.com")
        .or_else(|| name.strip_suffix(".amazonaws.com.cn"))?;
    let labels: Vec<&str> = stem.split('.').collect();
    // The service label is the last "s3" or "s3-..." label; the bucket name
    // (which may itself hold dots) is everything before it.
    let index = labels
        .iter()
        .rposition(|label| *label == "s3" || label.starts_with("s3-"))?;
    let service = labels[index];
    let bucket_end = labels[..index]
        .iter()
        .map(|label| label.len() + 1)
        .sum::<usize>();
    let bucket = (index > 0).then(|| &stem[..bucket_end - 1]);
    let region = match service.strip_prefix("s3-") {
        Some(rest) if is_region(rest) => Some(rest),
        Some("external-1") => Some("us-east-1"),
        Some(_) => None,
        None => labels[index + 1..]
            .iter()
            .copied()
            .find(|label| is_region(label)),
    };
    Some(S3Host { bucket, region })
}

/// `us-east-1`, `eu-central-2`, `ap-southeast-4`, `us-gov-west-1`, ...
fn is_region(label: &str) -> bool {
    let parts: Vec<&str> = label.split('-').collect();
    parts.len() >= 3
        && parts
            .last()
            .is_some_and(|part| part.chars().all(|c| c.is_ascii_digit()))
        && parts[..parts.len() - 1]
            .iter()
            .all(|part| !part.is_empty() && part.chars().all(|c| c.is_ascii_lowercase()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> RemoteLocation {
        RemoteLocation::parse(text).unwrap().unwrap()
    }

    #[test]
    fn s3_virtual_host_urls_are_s3_locations() {
        for (text, bucket, key, region) in [
            (
                "https://vh-a.s3.us-west-2.amazonaws.com/data/a.parquet",
                "vh-a",
                "data/a.parquet",
                Some("us-west-2"),
            ),
            ("https://vh-b.s3.amazonaws.com/a.csv", "vh-b", "a.csv", None),
            (
                "https://vh-c.s3-eu-west-1.amazonaws.com/x/y",
                "vh-c",
                "x/y",
                Some("eu-west-1"),
            ),
            (
                "https://my.dotted.vh-d.s3.dualstack.ap-south-1.amazonaws.com/k",
                "my.dotted.vh-d",
                "k",
                Some("ap-south-1"),
            ),
            (
                "https://vh-e.s3.cn-north-1.amazonaws.com.cn/k",
                "vh-e",
                "k",
                Some("cn-north-1"),
            ),
            (
                "HTTPS://VH-F.S3.US-EAST-2.AMAZONAWS.COM/Key",
                "vh-f",
                "Key",
                Some("us-east-2"),
            ),
        ] {
            let location = parse(text);
            assert_eq!(location.scheme, RemoteScheme::S3, "{text}");
            assert_eq!(location.authority, bucket, "{text}");
            assert_eq!(location.key, key, "{text}");
            assert_eq!(s3_url_region(bucket).as_deref(), region, "{text}");
            assert_eq!(location.to_string(), format!("s3://{bucket}/{key}"));
        }
    }

    #[test]
    fn s3_path_style_urls_are_s3_locations() {
        for (text, bucket, key, region) in [
            (
                "https://s3.us-west-1.amazonaws.com/ps-a/data/b.parquet",
                "ps-a",
                "data/b.parquet",
                Some("us-west-1"),
            ),
            ("https://s3.amazonaws.com/ps-b/b.csv", "ps-b", "b.csv", None),
            (
                "https://s3-ca-central-1.amazonaws.com/ps-c/k",
                "ps-c",
                "k",
                Some("ca-central-1"),
            ),
            (
                "https://s3-external-1.amazonaws.com/ps-d/k",
                "ps-d",
                "k",
                Some("us-east-1"),
            ),
            (
                "http://s3.dualstack.eu-north-1.amazonaws.com/ps-e/k",
                "ps-e",
                "k",
                Some("eu-north-1"),
            ),
        ] {
            let location = parse(text);
            assert_eq!(location.scheme, RemoteScheme::S3, "{text}");
            assert_eq!(location.authority, bucket, "{text}");
            assert_eq!(location.key, key, "{text}");
            assert_eq!(s3_url_region(bucket).as_deref(), region, "{text}");
        }
        assert!(RemoteLocation::parse("https://s3.us-west-1.amazonaws.com/").is_err());
    }

    #[test]
    fn azure_blob_urls_are_wasbs_locations() {
        let location = parse("https://acct.blob.core.windows.net/container/dir/c.parquet");
        assert_eq!(location.scheme, RemoteScheme::Wasbs { secure: true });
        assert_eq!(location.authority, "container@acct.blob.core.windows.net");
        assert_eq!(location.key, "dir/c.parquet");
        assert_eq!(
            location.to_string(),
            "wasbs://container@acct.blob.core.windows.net/dir/c.parquet"
        );
        // The parsed form and the scheme form name the same location.
        assert_eq!(
            location,
            parse("wasbs://container@acct.blob.core.windows.net/dir/c.parquet")
        );

        let insecure = parse("http://acct.blob.core.windows.net/container/k");
        assert_eq!(insecure.scheme, RemoteScheme::Wasbs { secure: false });

        let gov = parse("https://acct.blob.core.usgovcloudapi.net/c/k");
        assert_eq!(gov.authority, "c@acct.blob.core.usgovcloudapi.net");

        assert!(RemoteLocation::parse("https://acct.blob.core.windows.net/").is_err());
    }

    #[test]
    fn other_urls_are_read_only_internet_locations() {
        let location = parse("https://example.org:8443/files/../data/d.parquet");
        assert_eq!(location.scheme, RemoteScheme::Web { secure: true });
        assert_eq!(location.authority, "example.org:8443");
        assert_eq!(location.key, "data/d.parquet");
        assert_eq!(
            location.to_string(),
            "https://example.org:8443/data/d.parquet"
        );
        assert_eq!(
            parse("http://h/x").scheme,
            RemoteScheme::Web { secure: false }
        );
        // Other AWS service hosts are not S3.
        assert_eq!(
            parse("https://ec2.us-east-1.amazonaws.com/k").scheme,
            RemoteScheme::Web { secure: true }
        );
        for bad in [
            "https://h/a?x=1",
            "https://h/a#f",
            "https:/h/a",
            "https:///a",
            "https://u@h/a",
        ] {
            assert!(RemoteLocation::parse(bad).is_err(), "{bad}");
        }
    }
}
