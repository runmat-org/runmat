use super::*;
use std::{error::Error, io};

#[test]
fn public_identifier_and_message_keep_the_typed_socket_cause() {
    let source = io::Error::new(io::ErrorKind::ConnectionRefused, "peer refused");
    let error = with_source(
        "tcpclient",
        &runmat_builtins::TCPCLIENT_ERROR_CONNECT_FAILED,
        format!("tcpclient: unable to connect ({source})"),
        source,
    );
    assert_eq!(
        error.identifier(),
        runmat_builtins::TCPCLIENT_ERROR_CONNECT_FAILED.identifier
    );
    assert!(error.message().contains("unable to connect"));
    assert_eq!(error.gpu_gather_retry, GpuGatherRetry::Never);
    assert_eq!(
        Error::source(&error)
            .and_then(|source| source.downcast_ref::<io::Error>())
            .map(io::Error::kind),
        Some(io::ErrorKind::ConnectionRefused)
    );
}
