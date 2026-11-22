use super::*;
use runmat_execution::{cancellation::CancellationSource, CancellationReason};
use std::{cell::Cell, future::ready};

mod private_bus;

const NAMESPACE: Uuid = Uuid::from_u128(0x102030405060708090a0b0c0d0e0f011);
const OTHER_NAMESPACE: Uuid = Uuid::from_u128(0x112030405060708090a0b0c0d0e0f011);
const SYNTHETIC: &str = "disposable synthetic — never use a real value";

fn fixture_attributes() -> EntryAttributes {
    EntryAttributes::new(NAMESPACE, &ScriptSecretName::parse("Site/Key").unwrap())
}

const SELECTED_COLLECTION: &str = "/org/freedesktop/secrets/collection/assigned_72";
const OTHER_COLLECTION: &str = "/org/freedesktop/secrets/collection/assigned_73";

fn fixture_collection(namespace: Uuid, path: &str) -> VaultResult<VaultCollection> {
    VaultCollection::new(namespace, OwnedObjectPath::try_from(path).unwrap())
}

#[tokio::test]
async fn native_vault_refuses_revoked_requests_before_bus_access() {
    let cancellation = CancellationSource::new();
    cancellation.cancel(CancellationReason::User);
    let invalid_runtime = Path::new("/must-not-open-a-user-bus");
    assert!(matches!(
        LinuxScriptVault::bind(
            fixture_collection(NAMESPACE, SELECTED_COLLECTION).unwrap(),
            invalid_runtime,
            None,
            &cancellation.token(),
        )
        .await,
        Err(ScriptVaultError::Denied)
    ));
    assert!(matches!(
        LinuxScriptVault::bind(
            fixture_collection(NAMESPACE, SELECTED_COLLECTION).unwrap(),
            invalid_runtime,
            None,
            &CancellationSource::new().token(),
        )
        .await,
        Err(ScriptVaultError::Unavailable)
    ));
    for query in [ScriptVaultQuery::Probe, ScriptVaultQuery::Read] {
        assert!(matches!(
            project_query(
                query,
                &cancellation.token(),
                || async { panic!("revoked probe reached the bus") },
                || async { panic!("revoked read reached the bus") },
            )
            .await,
            Err(ScriptVaultError::Denied)
        ));
    }
}

#[test]
fn collection_and_exact_named_item_are_scoped() {
    assert!(matches!(
        fixture_collection(Uuid::nil(), SELECTED_COLLECTION),
        Err(ScriptVaultError::Denied)
    ));
    for invalid in [
        "/",
        "/org/freedesktop/secrets/aliases/default",
        "/org/freedesktop/secrets/collection/session",
        "/org/freedesktop/secrets/collection/login",
        "/org/freedesktop/secrets/collection/assigned_72/item",
    ] {
        assert!(matches!(
            fixture_collection(NAMESPACE, invalid),
            Err(ScriptVaultError::Denied)
        ));
    }
    let vault = fixture_collection(NAMESPACE, SELECTED_COLLECTION).unwrap();
    let other = fixture_collection(OTHER_NAMESPACE, OTHER_COLLECTION).unwrap();
    assert_ne!(vault.alias, other.alias);
    assert_eq!(
        vault.validate_collection(other.collection_path.as_str()),
        Err(ScriptVaultError::Denied)
    );
    assert_eq!(
        vault.validate_collection("/org/freedesktop/secrets/collection/login"),
        Err(ScriptVaultError::Denied)
    );
    assert_eq!(
        vault.validate_collection("/"),
        Err(ScriptVaultError::Unavailable)
    );
    assert_eq!(
        vault.validate_collection(vault.collection_path.as_str()),
        Ok(())
    );
    assert_eq!(
        require_distinct_collection(vault.collection_path.as_str(), "/"),
        Ok(())
    );
    assert_eq!(
        require_distinct_collection(
            vault.collection_path.as_str(),
            vault.collection_path.as_str()
        ),
        Err(ScriptVaultError::Denied)
    );

    let selected_owner = zbus::names::UniqueName::try_from(":1.1").unwrap().into();
    let replacement = zbus::names::UniqueName::try_from(":1.2").unwrap().into();
    assert_eq!(
        require_selected_owner(&selected_owner, &selected_owner),
        Ok(())
    );
    assert_eq!(
        require_selected_owner(&selected_owner, &replacement),
        Err(ScriptVaultError::Denied)
    );

    let exact = format!("{}/one", vault.collection_path);
    let sibling = format!("{}/one", other.collection_path);
    let prefix_collision = format!("{}more/one", vault.collection_path);
    let nested = format!("{}/one/two", vault.collection_path);
    assert_eq!(
        vault.select_item(vec![exact.as_str()], |path| path),
        Ok(exact.as_str())
    );
    assert_eq!(
        vault.select_item(Vec::<&str>::new(), |path| path),
        Err(ScriptVaultError::NotFound)
    );
    for malformed in [sibling, prefix_collision, nested] {
        assert_eq!(
            vault.select_item(vec![malformed.as_str()], |path| path),
            Err(ScriptVaultError::InvalidResponse)
        );
    }
    assert_eq!(
        vault.select_item(vec![exact.as_str(), exact.as_str()], |path| path),
        Err(ScriptVaultError::InvalidResponse)
    );

    let exact = fixture_attributes();
    let name = ScriptSecretName::parse("Site/Key").unwrap();
    let case = ScriptSecretName::parse("site/Key").unwrap();
    assert_ne!(
        exact.name_digest,
        EntryAttributes::new(NAMESPACE, &case).name_digest
    );
    assert_ne!(
        exact.name_digest,
        EntryAttributes::new(OTHER_NAMESPACE, &name).name_digest
    );
    let mut wire: HashMap<_, _> = exact
        .as_map()
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value.to_owned()))
        .collect();
    assert!(!wire.values().any(|value| value == name.as_str()));
    assert_eq!(exact.validate(&wire), Ok(()));
    wire.insert(
        "runmat-vault-namespace".to_owned(),
        other.namespace.simple().to_string(),
    );
    assert_eq!(
        exact.validate(&wire),
        Err(ScriptVaultError::InvalidResponse)
    );
}

#[tokio::test]
async fn probe_projects_found_without_invoking_read() {
    let source = CancellationSource::new();
    let observed_probes = Cell::new(0);
    let observed_reads = Cell::new(0);
    let absence = project_query(
        ScriptVaultQuery::Probe,
        &source.token(),
        || ready(Err(ScriptVaultError::NotFound)),
        || async { panic!("probe attempted a value lookup") },
    )
    .await;
    assert!(matches!(absence, Err(ScriptVaultError::NotFound)));
    let found = project_query(
        ScriptVaultQuery::Probe,
        &source.token(),
        || {
            observed_probes.set(observed_probes.get() + 1);
            ready(Ok(()))
        },
        || {
            observed_reads.set(observed_reads.get() + 1);
            ready(ScriptSecretValue::new(SYNTHETIC.to_owned()))
        },
    )
    .await;
    assert!(matches!(found, Ok(ScriptVaultReply::Found)));
    assert_eq!(observed_probes.get(), 1);
    assert_eq!(observed_reads.get(), 0);
    let read = project_query(
        ScriptVaultQuery::Read,
        &source.token(),
        || ready(Err(ScriptVaultError::HostFailure)),
        || {
            observed_reads.set(observed_reads.get() + 1);
            ready(ScriptSecretValue::new(SYNTHETIC.to_owned()))
        },
    )
    .await;
    assert_eq!(observed_reads.get(), 1);
    let Ok(ScriptVaultReply::Value(value)) = read else {
        panic!("explicit read must return a value");
    };
    assert!(!format!("{value:?}").contains(SYNTHETIC));
    assert!(value.into_revealed_text() == SYNTHETIC);

    let revoked = project_query(
        ScriptVaultQuery::Read,
        &source.token(),
        || ready(Err(ScriptVaultError::HostFailure)),
        || async {
            source.cancel(CancellationReason::User);
            ScriptSecretValue::new(SYNTHETIC.to_owned())
        },
    )
    .await;
    assert!(matches!(revoked, Err(ScriptVaultError::Denied)));
}

#[test]
fn validates_value_and_checks_cancellation_on_both_sides_of_read() {
    let source = CancellationSource::new();
    let token = source.token();
    assert!(matches!(
        read_exact(&token, || Ok(Zeroizing::new(vec![0xff]))),
        Err(ScriptVaultError::InvalidResponse)
    ));
    assert!(matches!(
        read_exact(&token, || Ok(Zeroizing::new(vec![
            b'a';
            MAX_VALUE_BYTES + 1
        ]))),
        Err(ScriptVaultError::ValueTooLarge)
    ));
    let revoked_during_call = read_exact(&token, || {
        source.cancel(CancellationReason::User);
        Ok(Zeroizing::new(SYNTHETIC.as_bytes().to_vec()))
    });
    assert!(matches!(revoked_during_call, Err(ScriptVaultError::Denied)));
    assert!(matches!(
        read_exact(&token, || panic!(
            "cancelled request attempted a value lookup"
        )),
        Err(ScriptVaultError::Denied)
    ));
    assert_eq!(require_unlocked(true), Err(ScriptVaultError::Denied));
}
