//! Host-owned remote job transport. The selected session retains this port;
//! authentication, endpoint trust and encrypted run storage remain host-owned.
pub struct RemoteJobCluster {
    /// Opaque local selection issued by this transport, never a credential.
    pub token: String,
    pub profile: String,
}
