use super::is_provider_download_failure;

#[test]
fn only_an_owning_provider_source_counts_as_failed_download_evidence() {
    let provider = crate::runtime_error::with_provider_execution_source(
        crate::build_runtime_error("download failed").build(),
        runmat_accelerate_api::ProviderExecutionError::from_source(std::io::Error::other(
            "device failure",
        )),
    );
    assert!(is_provider_download_failure(&provider));
    let invalid_download = crate::build_runtime_error("malformed provider payload")
        .with_identifier("RunMat:gpu:ProviderPayloadMismatch")
        .with_source(crate::dispatcher::ProviderDownloadPayloadMismatch)
        .build();
    assert!(is_provider_download_failure(&invalid_download));
    let allocation = crate::build_runtime_error("host allocation failed").build();
    assert!(!is_provider_download_failure(&allocation));
    let invalid_handle = crate::build_runtime_error("provider owner unavailable")
        .with_identifier("RunMat:gather:ProviderUnavailable")
        .build();
    assert!(!is_provider_download_failure(&invalid_handle));
    let cancellation = crate::build_runtime_error("cancelled")
        .with_identifier("RunMat:Cancelled")
        .build();
    assert!(!is_provider_download_failure(&cancellation));
}
