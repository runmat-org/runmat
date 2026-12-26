//! The messages by which two sides tell each other what they have taken over.

use runmat_execution_artifact::encryption::RunKeyMaterial;
use runmat_execution_transport_native::frame::{
    EncryptedFrameSession, FrameKind, FrameLimits, WireFrame,
};
use serde::{Deserialize, Serialize};

const SCHEMA_VERSION: u16 = 1;
const MAX_MESSAGE_BYTES: usize = 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) enum PositionKind {
    /// Asks for the other side's position and for the frames from
    /// `next_expected` on.
    Hello,
    Position,
    /// The sender has written everything and closes the route for good.
    End,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct PositionMessage {
    pub schema_version: u16,
    pub kind: PositionKind,
    /// Random, chosen once per route object.
    pub instance: [u8; 16],
    /// Number of the sender's connection.
    pub connection: u64,
    /// Instance and connection of the other side as the sender knows them.
    pub peer_instance: Option<[u8; 16]>,
    pub peer_connection: Option<u64>,
    /// The first data sequence the sender hasn't taken over.
    pub next_expected: u64,
}

impl PositionMessage {
    pub(super) const SCHEMA_VERSION: u16 = SCHEMA_VERSION;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RouteSide {
    Driver,
    Worker,
}

/// Seals and opens position messages under directions of their own.
pub(crate) struct PositionSession {
    /// The only sender for this direction in this process. It lives as long as
    /// the route, so no sequence is used twice.
    sender: EncryptedFrameSession,
    run_identity: String,
    session_id: [u8; 16],
    incoming: &'static str,
    run_key: RunKeyMaterial,
    limits: FrameLimits,
}

impl PositionSession {
    pub(crate) fn new(
        side: RouteSide,
        run_identity: &str,
        session_id: [u8; 16],
        run_key: &RunKeyMaterial,
        limits: FrameLimits,
    ) -> Result<Self, String> {
        const DRIVER: &str = "driver-to-worker-position";
        const WORKER: &str = "worker-to-driver-position";
        let (outgoing, incoming) = match side {
            RouteSide::Driver => (DRIVER, WORKER),
            RouteSide::Worker => (WORKER, DRIVER),
        };
        Ok(Self {
            sender: EncryptedFrameSession::new(
                run_identity,
                session_id,
                outgoing,
                1,
                run_key.clone(),
            )
            .map_err(|error| error.to_string())?,
            run_identity: run_identity.into(),
            session_id,
            incoming,
            run_key: run_key.clone(),
            limits,
        })
    }

    pub(super) fn seal(&mut self, message: &PositionMessage) -> Result<WireFrame, String> {
        let plaintext = serde_json::to_vec(message).map_err(|error| error.to_string())?;
        self.sender
            .seal(FrameKind::Position, &plaintext, self.limits)
            .map_err(|error| error.to_string())
    }

    /// The authenticated message, or `None` if it is forged or malformed.
    ///
    /// It can still be an old one. The caller accepts a message only from the
    /// instance it knows and with a higher sequence than the last one, and
    /// uses its position only with the current echo. A shared replay window
    /// would be weaker: messages recorded from an earlier process with the
    /// same key would move it past the sequences of the present one.
    pub(super) fn open(&self, frame: &WireFrame) -> Option<PositionMessage> {
        if frame.payload.len() > 2 * MAX_MESSAGE_BYTES {
            return None;
        }
        let plaintext = EncryptedFrameSession::new(
            self.run_identity.as_str(),
            self.session_id,
            self.incoming,
            1,
            self.run_key.clone(),
        )
        .ok()?
        .open(frame, self.limits)
        .ok()?;
        if plaintext.len() > MAX_MESSAGE_BYTES {
            return None;
        }
        serde_json::from_slice::<PositionMessage>(&plaintext)
            .ok()
            .filter(|message| message.schema_version == SCHEMA_VERSION)
    }
}
