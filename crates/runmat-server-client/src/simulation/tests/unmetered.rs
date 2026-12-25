//! Leases and receipts of plans that don't meter simulation.
use super::*;
use runmat_simulation_usage::OperationTotal;

fn lease_id() -> SimulationLeaseId {
    SimulationLeaseId::from_uuid(uuid::Uuid::from_u128(2))
}

fn settlement() -> SettleSimulationLease {
    SettleSimulationLease {
        outcome: SimulationOutcome::Completed,
        measurement_version: MeasurementVersion::parse("rsua-1").unwrap(),
        used_ops: CompletedUsage {
            solve: count(420),
            ..Default::default()
        },
        other_detail: None,
    }
}

/// The receipt of a finished run of 420 operations, charged `charged`.
fn receipt(charged: &str, waived: bool, unmetered: Option<bool>) -> Value {
    let request = settlement();
    let mut receipt = json!({
        "receiptId": SimulationReceiptId::from_uuid(uuid::Uuid::from_u128(3)),
        "leaseId": lease_id(),
        "orgId": OrgId::from_uuid(uuid::Uuid::from_u128(1)),
        "runId": start_request().run_id,
        "attempt": 1,
        "measurementVersion": "rsua-1",
        "kind": "meshAndSolve",
        "client": "cluster",
        "outcome": "completed",
        "usedOps": request.used_ops,
        "otherDetail": null,
        "totalOps": "420",
        "grantedOps": u64::MAX.to_string(),
        "budgetOps": u64::MAX.to_string(),
        "estimateOps": null,
        "chargedOps": charged,
        "waived": waived,
        "settledAt": "2099-01-01T00:00:00Z",
    });
    if let Some(unmetered) = unmetered {
        receipt["unmetered"] = json!(unmetered);
    }
    receipt
}

async fn settle(receipt: Value) -> Result<SimulationReceipt, SimulationLeaseError> {
    let (endpoint, server) = fixture(vec![(
        format!("POST /v1/simulation/leases/{}/settle", lease_id()),
        receipt.to_string(),
    )])
    .await;
    let settled = SimulationLeaseClient::new(&endpoint, "test-key")
        .unwrap()
        .settle(&lease_id(), &settlement())
        .await;
    server.await.unwrap();
    settled
}

#[tokio::test]
async fn an_unmetered_receipt_charges_nothing_and_is_accepted() {
    let settled = settle(receipt("0", false, Some(true))).await.unwrap();
    assert!(settled.unmetered && !settled.waived);
    assert_eq!(settled.charged_ops, OperationTotal::ZERO);
    assert_eq!(settled.total_ops.operations(), 420);
}

#[tokio::test]
async fn a_receipt_without_the_field_is_metered() {
    let settled = settle(receipt("420", false, None)).await.unwrap();
    assert!(!settled.unmetered);
    assert_eq!(settled.charged_ops.operations(), 420);
    assert!(settle(receipt("0", true, None)).await.unwrap().waived);
}

#[tokio::test]
async fn a_charge_that_disagrees_with_the_plan_is_refused() {
    for wrong in [
        receipt("420", false, Some(true)),
        receipt("420", true, Some(true)),
        receipt("0", false, Some(false)),
        receipt("0", false, None),
        receipt("419", false, None),
    ] {
        assert!(matches!(
            settle(wrong).await,
            Err(SimulationLeaseError::InvalidResponse(_))
        ));
    }
}

#[tokio::test]
async fn a_lease_says_whether_its_plan_is_unmetered() {
    let mut request = start_request();
    request.budget_ops = None;
    let org = OrgId::from_uuid(uuid::Uuid::from_u128(1));
    for (field, expected) in [(Some(true), true), (Some(false), false), (None, false)] {
        let mut lease = json!({
            "leaseId": lease_id(),
            "state": "active",
            "grantedOps": u64::MAX.to_string(),
            "budgetOps": u64::MAX.to_string(),
            "expiresAt": "2099-01-01T00:00:00Z",
            "heartbeatSeconds": 30,
            "waived": false,
        });
        if let Some(value) = field {
            lease["unmetered"] = json!(value);
        }
        let (endpoint, server) = fixture(vec![(
            format!("POST /v1/orgs/{org}/simulation/leases"),
            lease.to_string(),
        )])
        .await;
        let started = SimulationLeaseClient::new(&endpoint, "test-key")
            .unwrap()
            .start(&org, &request)
            .await
            .unwrap();
        assert_eq!(started.unmetered, expected);
        server.await.unwrap();
    }
}
