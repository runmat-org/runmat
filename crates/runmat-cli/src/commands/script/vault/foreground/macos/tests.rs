use super::*;
use runmat_execution::{cancellation::CancellationSource, CancellationReason};
use std::sync::atomic::{AtomicUsize, Ordering};

const NAMESPACE: Uuid = Uuid::from_bytes([1; 16]);

#[test]
fn only_the_selected_namespace_and_exact_name_define_the_account() {
    let name = ScriptSecretName::parse("fixture/Name").unwrap();
    let different_case = ScriptSecretName::parse("fixture/name").unwrap();
    let other_namespace = Uuid::from_bytes([2; 16]);
    assert_ne!(
        account_for(NAMESPACE, &name),
        account_for(NAMESPACE, &different_case)
    );
    assert_ne!(
        account_for(NAMESPACE, &name),
        account_for(other_namespace, &name)
    );
    assert!(!matches_scope_path(
        Path::new("/tmp/login.keychain-db"),
        NAMESPACE
    ));
    assert!(SelectedVaultFile::parse("/tmp/login.keychain-db".into()).is_err());
    let dedicated = PathBuf::from(format!("/tmp/runmat-script-vault-{NAMESPACE}.keychain-db"));
    assert!(matches_scope_path(&dedicated, NAMESPACE));
    assert!(!matches_scope_path(&dedicated, other_namespace));
    assert_eq!(
        SelectedVaultFile::parse(dedicated).unwrap().namespace,
        NAMESPACE
    );
}

#[test]
fn keychain_query_enables_return_data_only_for_read() {
    let boolean = |options: &CFDictionary<CFString, CFType>, field| {
        let field = unsafe { cf_key(field) };
        options
            .find(&field)
            .and_then(|value| value.downcast::<CFBoolean>())
            .map(bool::from)
    };
    for mode in [ScriptVaultQuery::Probe, ScriptVaultQuery::Read] {
        // Inspect the actual Core Foundation options without a keychain
        // handle. This dictionary is never passed to Security.framework.
        let options = query_options(
            CFArray::<SecKeychain>::from_CFTypes(&[]),
            "synthetic-account",
            mode,
        );
        assert_eq!(
            unsafe { boolean(&options, kSecReturnData) },
            Some(mode == ScriptVaultQuery::Read)
        );
        assert_eq!(
            unsafe { boolean(&options, kSecReturnAttributes) },
            Some(mode == ScriptVaultQuery::Probe)
        );
        let text = |key| {
            let key = unsafe { cf_key(key) };
            options
                .find(&key)
                .and_then(|value| value.downcast::<CFString>())
                .map(|value| value.to_string())
        };
        assert!(unsafe { text(kSecAttrService) }.as_deref() == Some(SERVICE));
        assert!(unsafe { text(kSecAttrAccount) }.as_deref() == Some("synthetic-account"));
        let search_list = unsafe { cf_key(kSecMatchSearchList) };
        assert!(options.contains_key(&search_list));
    }
}

#[derive(Default)]
struct SyntheticKeychain {
    probes: AtomicUsize,
    reads: AtomicUsize,
}

impl Keychain for SyntheticKeychain {
    fn probe_metadata(&self, _: &str, _: &CancellationToken) -> Result<(), ScriptVaultError> {
        self.probes.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn read_value(
        &self,
        _: &str,
        _: &CancellationToken,
    ) -> Result<ScriptSecretValue, ScriptVaultError> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        ScriptSecretValue::new("synthetic-opaque-value".into())
    }
}

#[tokio::test]
async fn probe_never_reads_data_and_pre_cancelled_requests_never_reach_backend() {
    let keychain = Arc::new(SyntheticKeychain::default());
    let provider = MacScriptVault {
        namespace: NAMESPACE,
        keychain: keychain.clone(),
    };
    let provider: &dyn RuntimeScriptSecretVault = &provider;
    let name = || ScriptSecretName::parse("fixture/Name").unwrap();
    assert!(matches!(
        provider
            .query(
                name(),
                ScriptVaultQuery::Probe,
                CancellationToken::default()
            )
            .await,
        Ok(ScriptVaultReply::Found),
    ));
    assert_eq!(keychain.probes.load(Ordering::SeqCst), 1);
    assert_eq!(keychain.reads.load(Ordering::SeqCst), 0);
    let cancelled = CancellationSource::new();
    cancelled.cancel(CancellationReason::User);
    assert!(matches!(
        provider
            .query(name(), ScriptVaultQuery::Read, cancelled.token())
            .await,
        Err(ScriptVaultError::Denied),
    ));
    assert_eq!(keychain.reads.load(Ordering::SeqCst), 0);
    assert!(matches!(
        provider
            .query(name(), ScriptVaultQuery::Read, CancellationToken::default())
            .await,
        Ok(ScriptVaultReply::Value(_)),
    ));
    assert_eq!(keychain.reads.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn native_open_rejects_invalid_or_revoked_selection_before_store_access() {
    let cancellation = CancellationSource::new();
    assert!(matches!(
        SelectedVaultFile::parse("relative-fixture.keychain-db".into()),
        Err(ScriptVaultError::Denied)
    ));
    cancellation.cancel(CancellationReason::User);
    let selected = PathBuf::from(format!("/tmp/runmat-script-vault-{NAMESPACE}.keychain-db"));
    assert!(matches!(
        SelectedVaultFile::parse(selected)
            .unwrap()
            .open(cancellation.token())
            .await,
        Err(ScriptVaultError::Denied)
    ));

    // Exercise only the filesystem identity check, with two ordinary
    // synthetic files. Neither file is passed to Security.framework.
    use std::{fs::OpenOptions, os::unix::fs::OpenOptionsExt};

    let root = tempfile::TempDir::new().unwrap();
    let path = root
        .path()
        .canonicalize()
        .unwrap()
        .join(format!("runmat-script-vault-{NAMESPACE}.keychain-db"));
    let create = |path: &Path| {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)
            .unwrap()
    };
    let original = create(&path);
    let identity = selected_file_identity(&path).unwrap();
    let replacement = path.with_extension("replacement");
    let _different_inode = create(&replacement);
    std::fs::rename(&replacement, &path).unwrap();
    assert!(matches!(
        expect_selected_identity(&path, identity),
        Err(ScriptVaultError::Denied)
    ));
    drop(original);
}

#[tokio::test]
async fn cancellation_does_not_publish_a_late_blocking_read() {
    let cancellation = CancellationSource::new();
    let (started, wait_for_start) = tokio::sync::oneshot::channel();
    let (release, wait_for_release) = std::sync::mpsc::channel();
    let lookup = blocking(cancellation.token(), move |_| {
        started.send(()).unwrap();
        wait_for_release.recv().unwrap();
        ScriptSecretValue::new("late-synthetic-opaque-value".into())
    });
    let revoke = async {
        wait_for_start.await.unwrap();
        cancellation.cancel(CancellationReason::User);
        release.send(()).unwrap();
    };
    let (outcome, ()) = tokio::join!(lookup, revoke);
    assert!(matches!(outcome, Err(ScriptVaultError::Denied)));
}
