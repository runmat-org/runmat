//! An active allocation of a cluster worker, with signed evidence.

use runmat_execution::security::{
    EndpointIdentityEvidence, EndpointIdentitySigner, EndpointRecipientKey, ExecutionTrustTier,
};
use runmat_execution_artifact::encryption::PortableExecutionEncryption;
use runmat_execution_transport_native::control::{DriverWorkerAllocation, ResourceRequest};

pub(super) fn worker_allocation(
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
        org_id: crate::remote::test_ids::TEST_ORG_ID.into(),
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
