use super::*;
#[test]
fn unobserved_admission_preserves_applicability_and_closed_resource_causes() {
    let queue_limited = ProviderResourceSnapshot {
        queue_depth: Some(0),
        queue_limit: Some(2),
        ..Default::default()
    };
    assert!(require_queue_bound(&queue_limited, None).is_err());
    assert!(require_queue_bound(&queue_limited, Some(0)).is_ok());
    assert!(require_queue_bound(&ProviderResourceSnapshot::default(), None).is_ok());
    for host_budget in [None, Some(1024)] {
        for code in [
            ProviderRejectionCode::UnsupportedOperation,
            ProviderRejectionCode::ResourceLimit,
            ProviderRejectionCode::ProviderUnavailable,
            ProviderRejectionCode::UnknownResourceEstimate,
        ] {
            let result = estimate(
                ProviderFeasibility::rejected(code, "fixture"),
                &ProviderResourceSnapshot::default(),
                host_budget,
            );
            if matches!(
                code,
                ProviderRejectionCode::UnsupportedOperation
                    | ProviderRejectionCode::UnknownResourceEstimate
            ) && host_budget.is_none()
            {
                assert!(result.unwrap().is_none());
            } else {
                let error = result.unwrap_err();
                let cause = error
                    .source
                    .as_ref()
                    .unwrap()
                    .downcast_ref::<runmat_accelerate_api::ProviderRejection>()
                    .unwrap();
                assert_eq!(cause.code, code);
                assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
            }
        }
    }
}
