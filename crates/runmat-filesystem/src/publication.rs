/// The durability established by a successful atomic publication.
///
/// Every successful publication is immediately visible as one complete byte sequence. Providers
/// report `Durable` only when they also guarantee that the published directory entry and content
/// survive a host crash. Remote and in-memory providers generally establish atomic visibility but
/// leave durable retention to their backing service.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PublicationDurability {
    AtomicVisibility,
    Durable,
}

/// Result of publishing one complete byte sequence at a previously absent path.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(
    tag = "kind",
    content = "result",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum AtomicCreateResult {
    Published { durability: PublicationDurability },
    Existing(Vec<u8>),
}

/// Evidence from an atomic replacement. An error from the operation means the
/// replacement was not published; this value means it was made atomically visible.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AtomicReplaceOutcome {
    pub durability: PublicationDurability,
    /// Original provider diagnostic when crash durability could not be confirmed.
    pub durability_diagnostic: Option<String>,
}

/// Separates the published name from the writer in a staged file name.
const STAGED_MARKER: &str = ".publish-";

/// The hidden name under which a file's bytes are written before they appear as `published`.
/// `unique` is a UUID.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn staged_file_name(published: &str, unique: uuid::Uuid) -> String {
    format!(".{published}{STAGED_MARKER}{}-{unique}", std::process::id())
}

/// Whether `name` is a file that a writer staged for publication. A writer removes its staged
/// file once the published name exists; one that is stopped in between leaves it behind. It never
/// holds content that a reader may use.
pub fn is_staged_file_name(name: &str) -> bool {
    const UNIQUE_LENGTH: usize = 36;
    let Some((published, writer)) = name
        .strip_prefix('.')
        .and_then(|name| name.rsplit_once(STAGED_MARKER))
    else {
        return false;
    };
    let Some((process, unique)) = writer.split_once('-') else {
        return false;
    };
    !published.is_empty()
        && !process.is_empty()
        && process.bytes().all(|byte| byte.is_ascii_digit())
        && unique.len() == UNIQUE_LENGTH
        && unique
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() || byte == b'-')
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn staged_names_are_recognized_and_published_names_are_not() {
        let staged = staged_file_name("run.json", uuid::Uuid::new_v4());
        assert!(is_staged_file_name(&staged));
        for name in [
            "run.json",
            ".run.json",
            ".run.json.publish-12",
            ".run.json.publish-12-abc",
            &staged[1..],
        ] {
            assert!(!is_staged_file_name(name), "{name}");
        }
    }
}
