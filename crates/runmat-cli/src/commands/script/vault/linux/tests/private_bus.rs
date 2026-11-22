//! Synthetic Secret Service on a disposable daemon; never the desktop bus.

use super::*;
use std::{
    fs,
    os::unix::fs::PermissionsExt,
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    time::Duration,
};
use zbus::{fdo, message::Header, Connection};

const ITEM: &str = "/org/freedesktop/secrets/collection/assigned_72/fixture";
const SESSION: &str = "/org/freedesktop/secrets/session/fixture";

#[derive(Default)]
struct ServiceState {
    active: Option<(String, session::SessionKey)>,
    alias_calls: usize,
    // OpenSession, GetSecret, Close respectively.
    calls: [usize; 3],
}

fn path(text: &'static str) -> OwnedObjectPath {
    OwnedObjectPath::try_from(text).unwrap()
}

fn invalid_request() -> fdo::Error {
    fdo::Error::Failed("invalid private vault fixture request".to_owned())
}

fn sender<'a>(header: &'a Header<'_>) -> fdo::Result<&'a str> {
    header
        .sender()
        .map(|name| name.as_str())
        .ok_or_else(invalid_request)
}

fn owner_matches(state: &ServiceState, header: &Header<'_>) -> fdo::Result<()> {
    let caller = sender(header)?;
    state
        .active
        .as_ref()
        .is_some_and(|(owner, _)| owner == caller)
        .then_some(())
        .ok_or_else(invalid_request)
}

struct Service(Arc<Mutex<ServiceState>>);

#[zbus::interface(name = "org.freedesktop.Secret.Service")]
impl Service {
    fn read_alias(&self, alias: &str) -> OwnedObjectPath {
        self.0.lock().unwrap().alias_calls += 1;
        let selected = fixture_collection(NAMESPACE, SELECTED_COLLECTION).unwrap();
        if selected.alias == alias {
            selected.collection_path
        } else {
            path("/")
        }
    }

    #[zbus(out_args("output", "result"))]
    fn open_session(
        &self,
        algorithm: &str,
        input: OwnedValue,
        #[zbus(header)] header: Header<'_>,
    ) -> fdo::Result<(OwnedValue, OwnedObjectPath)> {
        let mut state = self.0.lock().unwrap();
        state.calls[0] += 1;
        if algorithm != session::ALGORITHM || state.active.is_some() {
            return Err(invalid_request());
        }
        let peer: Vec<u8> = input.try_into().map_err(|_| invalid_request())?;
        let handshake = session::Handshake::new().map_err(|_| invalid_request())?;
        let public = OwnedValue::try_from(Value::from(handshake.public_bytes()))
            .map_err(|_| invalid_request())?;
        let key = handshake.complete(&peer).map_err(|_| invalid_request())?;
        state.active = Some((sender(&header)?.to_owned(), key));
        Ok((public, path(SESSION)))
    }
}

struct Collection;

#[zbus::interface(name = "org.freedesktop.Secret.Collection")]
impl Collection {
    #[zbus(property)]
    fn locked(&self) -> bool {
        false
    }

    fn search_items(&self, attributes: HashMap<String, String>) -> Vec<OwnedObjectPath> {
        if fixture_attributes().validate(&attributes).is_ok() {
            vec![path(ITEM)]
        } else {
            vec![]
        }
    }
}

struct Item(Arc<Mutex<ServiceState>>);

#[zbus::interface(name = "org.freedesktop.Secret.Item")]
impl Item {
    #[zbus(property)]
    fn locked(&self) -> bool {
        false
    }

    #[zbus(property)]
    fn attributes(&self) -> HashMap<String, String> {
        fixture_attributes()
            .as_map()
            .into_iter()
            .map(|(name, value)| (name.to_owned(), value.to_owned()))
            .collect()
    }

    #[zbus(out_args("secret"))]
    fn get_secret(
        &self,
        session: OwnedObjectPath,
        #[zbus(header)] header: Header<'_>,
    ) -> fdo::Result<(session::WireSecret,)> {
        let mut state = self.0.lock().unwrap();
        state.calls[1] += 1;
        if session.as_str() != SESSION {
            return Err(invalid_request());
        }
        owner_matches(&state, &header)?;
        let (_, key) = state.active.as_ref().ok_or_else(invalid_request)?;
        let iv = vec![7; 16]; // One reply with this synthetic session key.
        let ciphertext = key
            .encrypt_fixture(SYNTHETIC.as_bytes(), &iv)
            .map_err(|_| invalid_request())?;
        // One D-Bus struct argument, rather than four top-level arguments.
        Ok(((session, iv, ciphertext, "text/plain; charset=utf-8".into()),))
    }
}

struct Session(Arc<Mutex<ServiceState>>);

#[zbus::interface(name = "org.freedesktop.Secret.Session")]
impl Session {
    fn close(&self, #[zbus(header)] header: Header<'_>) -> fdo::Result<()> {
        let mut state = self.0.lock().unwrap();
        state.calls[2] += 1;
        owner_matches(&state, &header)?;
        state.active = None;
        Ok(())
    }
}

async fn own_service(bus: &LocalSessionBus) -> (Connection, Arc<Mutex<ServiceState>>) {
    let connection = bus.connect().await.unwrap();
    let server = connection.object_server();
    let state = Arc::new(Mutex::new(ServiceState::default()));
    assert!(server.at(ROOT, Service(Arc::clone(&state))).await.unwrap());
    assert!(server.at(SELECTED_COLLECTION, Collection).await.unwrap());
    assert!(server.at(ITEM, Item(Arc::clone(&state))).await.unwrap());
    assert!(server
        .at(SESSION, Session(Arc::clone(&state)))
        .await
        .unwrap());
    connection.request_name(SERVICE).await.unwrap();
    (connection, state)
}

struct PrivateDaemon(Child);

impl Drop for PrivateDaemon {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

async fn start_bus(directory: &tempfile::TempDir) -> (PrivateDaemon, LocalSessionBus) {
    fs::set_permissions(directory.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let socket = directory.path().join("bus");
    let socket = socket.to_str().unwrap();
    assert!(socket
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || b"/-_.".contains(&byte)));
    let config = directory.path().join("bus.conf");
    // No service directory, inherited session address, or external config.
    fs::write(
        &config,
        format!(
            "<busconfig><type>session</type><listen>unix:path={socket}</listen>\
             <auth>EXTERNAL</auth><policy context=\"default\">\
             <allow user=\"*\"/><allow send_destination=\"*\"/><allow receive_sender=\"*\"/>\
             <allow own=\"*\"/></policy></busconfig>"
        ),
    )
    .unwrap();
    let mut daemon = PrivateDaemon(
        Command::new("/usr/bin/dbus-daemon")
            .arg("--nofork")
            .arg(format!("--config-file={}", config.display()))
            .env_clear()
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("private vault fixture requires /usr/bin/dbus-daemon"),
    );
    let bus = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            assert!(daemon.0.try_wait().unwrap().is_none(), "private bus exited");
            if let Some(bus) = LocalSessionBus::capture_private_fixture(directory) {
                break bus;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("private vault fixture bus did not become ready");
    (daemon, bus)
}

#[tokio::test]
#[ignore = "requires /usr/bin/dbus-daemon for a disposable private service"]
async fn selected_linux_vault_uses_only_the_private_encrypted_service() {
    let directory = tempfile::Builder::new()
        .prefix("runmat-vault-fixture-")
        .tempdir_in("/tmp")
        .unwrap();
    let (_daemon, bus) = start_bus(&directory).await;
    tokio::time::timeout(Duration::from_secs(30), async {
        let (original, service) = own_service(&bus).await;
        let cancellation = CancellationSource::new();
        let selected = fixture_collection(NAMESPACE, SELECTED_COLLECTION).unwrap();
        let wrong_collection = fixture_collection(NAMESPACE, OTHER_COLLECTION).unwrap();
        assert!(matches!(
            LinuxScriptVault::bind_selected_bus(
                wrong_collection,
                bus.clone(),
                &cancellation.token()
            )
            .await,
            Err(ScriptVaultError::Denied)
        ));
        let vault =
            LinuxScriptVault::bind_selected_bus(selected, bus.clone(), &cancellation.token())
                .await
                .unwrap();
        let query = |name: &str, kind| {
            vault.query(
                ScriptSecretName::parse(name).unwrap(),
                kind,
                cancellation.token(),
            )
        };
        assert!(matches!(
            query("Site/Key", ScriptVaultQuery::Probe).await,
            Ok(ScriptVaultReply::Found)
        ));
        for kind in [ScriptVaultQuery::Probe, ScriptVaultQuery::Read] {
            assert!(matches!(
                query("site/Key", kind).await,
                Err(ScriptVaultError::NotFound)
            ));
        }
        assert_eq!(service.lock().unwrap().calls, [0; 3]);
        match query("Site/Key", ScriptVaultQuery::Read).await.unwrap() {
            ScriptVaultReply::Value(value) => assert!(value.into_revealed_text() == SYNTHETIC),
            _ => panic!("selected read did not return a value"),
        }
        let alias_calls = {
            let state = service.lock().unwrap();
            assert_eq!(state.calls, [1, 1, 1]);
            assert!(state.active.is_none());
            state.alias_calls
        };

        // Keep the original unique owner and its objects live; only retire its
        // well-known-name lease. The selected client must not use either service.
        assert!(original.release_name(SERVICE).await.unwrap());
        let (replacement, replaced) = own_service(&bus).await;
        assert_ne!(original.unique_name(), replacement.unique_name());
        for kind in [ScriptVaultQuery::Probe, ScriptVaultQuery::Read] {
            assert!(matches!(
                query("Site/Key", kind).await,
                Err(ScriptVaultError::Denied)
            ));
        }
        let original_state = service.lock().unwrap();
        assert_eq!(original_state.calls, [1, 1, 1]);
        assert_eq!(original_state.alias_calls, alias_calls);
        let replacement_state = replaced.lock().unwrap();
        assert_eq!(replacement_state.calls, [0; 3]);
        assert_eq!(replacement_state.alias_calls, 0);
    })
    .await
    .expect("private vault fixture timed out");
}
