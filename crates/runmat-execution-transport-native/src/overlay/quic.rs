use std::io;
use std::net::{SocketAddr, UdpSocket};
use std::num::NonZeroU16;
use std::sync::Arc;
use std::time::Duration;

use quinn::{ClientConfig, Connection, Endpoint, EndpointConfig, ServerConfig};

mod runtime;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use sha2::Digest as _;

use super::OverlayRoute;
use crate::frame::{FrameLimits, WireFrame};
use crate::{TransportError, TransportResult};

/// Validated direct-route intent. Socket/TLS composition lands with secure
/// delivery in E12; callers cannot silently downgrade to relay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectQuicRoute(pub OverlayRoute);

impl DirectQuicRoute {
    pub fn new(authority: impl Into<String>) -> Option<Self> {
        let authority = authority.into();
        (!authority.trim().is_empty()).then_some(Self(OverlayRoute::DirectQuic { authority }))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedQuicEndpoint {
    pub authority: SocketAddr,
    pub server_name: String,
    pub certificate_der: Vec<u8>,
}

impl PinnedQuicEndpoint {
    pub fn validate(&self) -> TransportResult<()> {
        if self.server_name.is_empty()
            || self.server_name.len() > 253
            || !self.server_name.is_ascii()
            || self.certificate_der.is_empty()
            || self.certificate_der.len() > 16 * 1024
        {
            return Err(TransportError::StaleAuthority);
        }
        Ok(())
    }
}

impl TryFrom<&runmat_execution::security::DirectQuicEndpoint> for PinnedQuicEndpoint {
    type Error = TransportError;

    fn try_from(
        endpoint: &runmat_execution::security::DirectQuicEndpoint,
    ) -> Result<Self, Self::Error> {
        let pinned = Self {
            authority: endpoint
                .authority
                .parse()
                .map_err(|_| TransportError::StaleAuthority)?,
            server_name: endpoint.server_name.clone(),
            certificate_der: endpoint.certificate_der.clone(),
        };
        pinned.validate()?;
        let actual = hex::encode(sha2::Sha256::digest(&pinned.certificate_der));
        if actual != endpoint.certificate_sha256 {
            return Err(TransportError::StaleAuthority);
        }
        Ok(pinned)
    }
}

/// Port policy for an explicitly selected direct worker listener. It does
/// not choose an interface, change the pinned hostname, or publish a route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuicListenerPorts(Option<(NonZeroU16, NonZeroU16)>);

impl QuicListenerPorts {
    /// Ask the OS to select an ephemeral port for this listener.
    pub const EPHEMERAL: Self = Self(None);

    /// Admit nonzero ordered bounds, with both endpoints included. A fixed
    /// port is represented by equal bounds. Zero has its own ephemeral form.
    pub fn inclusive(first: u16, last: u16) -> Option<Self> {
        let first = NonZeroU16::new(first)?;
        let last = NonZeroU16::new(last)?;
        (first <= last).then_some(Self(Some((first, last))))
    }

    pub fn inclusive_bounds(self) -> Option<(u16, u16)> {
        self.0.map(|(first, last)| (first.get(), last.get()))
    }

    fn bind(self, mut interface: SocketAddr) -> io::Result<UdpSocket> {
        let Some((first, last)) = self.inclusive_bounds() else {
            return UdpSocket::bind(interface);
        };
        for port in first..last {
            interface.set_port(port);
            match UdpSocket::bind(interface) {
                Ok(socket) => return Ok(socket),
                // Continue only when this candidate is occupied. An invalid
                // interface or denied bind must not change the selected scope.
                Err(error) if error.kind() == io::ErrorKind::AddrInUse => {}
                Err(error) => return Err(error),
            }
        }
        interface.set_port(last);
        UdpSocket::bind(interface)
    }
}

impl From<runmat_execution::host::ListenerPorts> for QuicListenerPorts {
    fn from(ports: runmat_execution::host::ListenerPorts) -> Self {
        match ports.inclusive_bounds() {
            Some((first, last)) => Self::inclusive(first, last).unwrap_or(Self::EPHEMERAL),
            None => Self::EPHEMERAL,
        }
    }
}

pub struct QuicOverlayListener {
    endpoint: Endpoint,
    limits: FrameLimits,
    ports: QuicListenerPorts,
}

impl QuicOverlayListener {
    pub fn bind(
        mut authority: SocketAddr,
        certificate_chain: Vec<Vec<u8>>,
        private_key_pkcs8: Vec<u8>,
        limits: FrameLimits,
    ) -> TransportResult<Self> {
        let ports = match NonZeroU16::new(authority.port()) {
            Some(port) => QuicListenerPorts(Some((port, port))),
            None => QuicListenerPorts::EPHEMERAL,
        };
        authority.set_port(0);
        Self::bind_with_ports(
            authority,
            ports,
            certificate_chain,
            private_key_pkcs8,
            limits,
        )
    }

    /// Open the actual authenticated direct worker listener using the
    /// host-selected local interface (with port zero). On success this
    /// listener retains the exact socket that won the bind. Discover its
    /// bound port through `local_addr`, not through the requested policy.
    pub fn bind_with_ports(
        interface: SocketAddr,
        ports: QuicListenerPorts,
        certificate_chain: Vec<Vec<u8>>,
        private_key_pkcs8: Vec<u8>,
        limits: FrameLimits,
    ) -> TransportResult<Self> {
        if interface.port() != 0 {
            return Err(unavailable(
                "QUIC listener interface must not carry a separate port",
            ));
        }
        if certificate_chain.is_empty() {
            return Err(TransportError::StaleAuthority);
        }
        let certificates = certificate_chain
            .into_iter()
            .map(CertificateDer::from)
            .collect::<Vec<_>>();
        let private_key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(private_key_pkcs8));
        let mut config =
            ServerConfig::with_single_cert(certificates, private_key).map_err(unavailable)?;
        config.transport_config(transport_config(limits));
        let socket = ports.bind(interface).map_err(unavailable)?;
        let endpoint = Endpoint::new(
            EndpointConfig::default(),
            Some(config),
            socket,
            runtime::shared()?,
        )
        .map_err(unavailable)?;
        Ok(Self {
            endpoint,
            limits,
            ports,
        })
    }

    /// Open the listener for a session under its `pctconfig` settings: the
    /// port comes from the session's port range (or is ephemeral).
    pub fn bind_with_settings(
        interface: SocketAddr,
        settings: &runmat_execution::host::ListenerSettings,
        certificate_chain: Vec<Vec<u8>>,
        private_key_pkcs8: Vec<u8>,
        limits: FrameLimits,
    ) -> TransportResult<Self> {
        Self::bind_with_ports(
            interface,
            settings.ports.into(),
            certificate_chain,
            private_key_pkcs8,
            limits,
        )
    }

    /// The route peers use to reach this listener: the session's hostname
    /// with the bound port. `None` when the session has no hostname.
    pub fn advertised_route(
        &self,
        settings: &runmat_execution::host::ListenerSettings,
    ) -> TransportResult<Option<DirectQuicRoute>> {
        let port = self.local_addr()?.port();
        Ok(settings
            .hostname
            .as_ref()
            .and_then(|name| DirectQuicRoute::new(name.authority(port))))
    }

    pub fn port_selection(&self) -> QuicListenerPorts {
        self.ports
    }

    pub fn local_addr(&self) -> TransportResult<SocketAddr> {
        self.endpoint.local_addr().map_err(unavailable)
    }

    pub async fn accept(&self) -> TransportResult<QuicOverlayConnection> {
        let incoming = self
            .endpoint
            .accept()
            .await
            .ok_or_else(|| TransportError::Unavailable("QUIC listener closed".into()))?;
        let connection = incoming.await.map_err(unavailable)?;
        Ok(QuicOverlayConnection {
            connection,
            limits: self.limits,
            _endpoint: None,
        })
    }
}

pub struct QuicOverlayConnection {
    connection: Connection,
    limits: FrameLimits,
    // A client endpoint must outlive its connection.
    _endpoint: Option<Endpoint>,
}

impl QuicOverlayConnection {
    pub async fn connect(
        bind_address: SocketAddr,
        pinned: &PinnedQuicEndpoint,
        limits: FrameLimits,
    ) -> TransportResult<Self> {
        pinned.validate()?;
        let mut roots = rustls::RootCertStore::empty();
        roots
            .add(CertificateDer::from(pinned.certificate_der.clone()))
            .map_err(unavailable)?;
        let mut config =
            ClientConfig::with_root_certificates(Arc::new(roots)).map_err(unavailable)?;
        config.transport_config(transport_config(limits));
        // Preserve Quinn's dual-stack client policy while binding its reactor to
        // the transport's executor, rather than the caller's current runtime.
        let socket = socket2::Socket::new(
            socket2::Domain::for_address(bind_address),
            socket2::Type::DGRAM,
            Some(socket2::Protocol::UDP),
        )
        .map_err(unavailable)?;
        if bind_address.is_ipv6() {
            socket.set_only_v6(false).map_err(unavailable)?;
        }
        socket.bind(&bind_address.into()).map_err(unavailable)?;
        let mut endpoint = Endpoint::new(
            EndpointConfig::default(),
            None,
            socket.into(),
            runtime::shared()?,
        )
        .map_err(unavailable)?;
        endpoint.set_default_client_config(config);
        let connection = endpoint
            .connect(pinned.authority, &pinned.server_name)
            .map_err(unavailable)?
            .await
            .map_err(unavailable)?;
        Ok(Self {
            connection,
            limits,
            _endpoint: Some(endpoint),
        })
    }

    pub async fn send(&self, frame: &WireFrame) -> TransportResult<()> {
        let bytes = frame.encode(self.limits)?;
        let mut stream = self.connection.open_uni().await.map_err(unavailable)?;
        stream.write_all(&bytes).await.map_err(unavailable)?;
        stream.finish().map_err(unavailable)
    }

    pub async fn receive(&self) -> TransportResult<WireFrame> {
        let mut stream = self.connection.accept_uni().await.map_err(unavailable)?;
        let bytes = stream
            .read_to_end(self.limits.maximum_frame_bytes)
            .await
            .map_err(unavailable)?;
        WireFrame::decode(&bytes, self.limits)
    }

    pub fn close(&self) {
        self.connection.close(0_u32.into(), b"runmat-close");
    }
}

fn transport_config(limits: FrameLimits) -> Arc<quinn::TransportConfig> {
    let mut config = quinn::TransportConfig::default();
    // Numerical kernels may legitimately run longer than QUIC's default idle interval. Transport
    // liveness is maintained here; request inactivity and execution deadlines remain owned by the
    // control channel and task contract respectively.
    config.keep_alive_interval(Some(Duration::from_secs(10)));
    config.max_concurrent_uni_streams(64_u32.into());
    config.max_concurrent_bidi_streams(0_u32.into());
    config.receive_window(
        u32::try_from(limits.maximum_frame_bytes.saturating_mul(64))
            .unwrap_or(u32::MAX)
            .into(),
    );
    Arc::new(config)
}

fn unavailable(error: impl std::fmt::Display) -> TransportError {
    TransportError::Unavailable(error.to_string())
}
