//! Server-issued identifiers for remote driver fixtures. A `DriverAuthority`
//! holds a typed organization and driver-lease identifier, so fixtures build
//! them in the Server's prefixed form.
use runmat_execution::security::{
    EndpointIdentityEvidence, EndpointIdentitySigner, EndpointRecipientKey, ExecutionTrustTier,
};
use runmat_execution_artifact::encryption::PortableExecutionEncryption;
use runmat_execution_transport_native::control::{DriverWorkerAllocation, ResourceRequest};
use runmat_server_client::ids::{ExecutionDriverLeaseId, OrgId};

/// Organization identifier shared by driver authorities and endpoint evidence.
pub(crate) const TEST_ORG_ID: &str = "org_00000000000000000000000000000001";

pub(crate) fn test_org_id() -> OrgId {
    OrgId::parse(TEST_ORG_ID).unwrap()
}

/// Driver-lease identifier for the lease that holds `fence`.
pub(crate) fn test_driver_lease_id(fence: u64) -> ExecutionDriverLeaseId {
    ExecutionDriverLeaseId::parse(&format!("drv_{fence:032x}")).unwrap()
}

/// An active worker of `run_id` whose endpoint evidence is signed.
pub(crate) fn worker_allocation(
    run_id: &str,
    allocation_id: &str,
    entropy: u8,
    resources: &ResourceRequest,
) -> DriverWorkerAllocation {
    let now = u64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis(),
    )
    .unwrap();
    let (recipient, _) = PortableExecutionEncryption
        .recipient_from_entropy_with_derived_fingerprint(
            [entropy; 32],
            now.saturating_sub(30_000),
            now + 3_600_000,
        )
        .unwrap();
    let signer = EndpointIdentitySigner::from_secret([entropy + 20; 32]).unwrap();
    let mut evidence = EndpointIdentityEvidence {
        schema_version: 1,
        org_id: TEST_ORG_ID.into(),
        cluster_id: "cluster-1".into(),
        node_id: format!("node-{allocation_id}"),
        allocation_lease_id: allocation_id.into(),
        fencing_token: 1,
        run_identity: run_id.into(),
        identity_public_key: signer.public_key().to_vec(),
        identity_fingerprint: signer.fingerprint(),
        recipient: EndpointRecipientKey {
            suite: "x25519-hkdf-sha256-aes128gcm-v1".into(),
            public_key: recipient.public_key,
            fingerprint: recipient.fingerprint,
            valid_after_unix_millis: recipient.valid_after_unix_millis,
            valid_before_unix_millis: recipient.valid_before_unix_millis,
        },
        direct_quic_endpoints: Vec::new(),
        trust_tier: ExecutionTrustTier::CustomerTrusted,
        attestation_class: None,
        attestation_evidence: None,
        issued_at_unix_millis: now,
        expires_at_unix_millis: now + 3_600_000,
        signature: vec![0; 64],
    };
    signer.sign(&mut evidence).unwrap();
    DriverWorkerAllocation {
        allocation_lease_id: allocation_id.into(),
        fencing_token: 1,
        state: "active".into(),
        resources: resources.clone(),
        accelerator_devices: Vec::new(),
        host: crate::test_support::host_inventory(),
        endpoint_identity: Some(evidence),
        run_key_envelope_authorized: false,
    }
}
