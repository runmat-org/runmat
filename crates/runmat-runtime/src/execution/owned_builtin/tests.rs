use super::*;
use crate::context::host_allocation::{HostAllocationPlan, HostAllocationReceipt};

#[test]
fn compiled_owned_binding_quotes_the_worker_continuation() {
    use runmat_execution::resource::{Capability, ResourceRequest};
    use runmat_execution::value::{ElementType, InlineValue, ValuePayload};
    use runmat_execution::{
        Digest, OwnedBuiltinDenseOutputContract, OwnedBuiltinResponseContract,
        OWNED_BUILTIN_FAILURE_WIRE_BYTES, OWNED_BUILTIN_WORK_SCHEMA_VERSION,
    };
    use std::collections::BTreeSet;

    let binding = OwnedBuiltinBinding {
        name: "qz".into(),
        variant: "default".into(),
        catalog: Digest::from_bytes(builtin_catalog_fingerprint()),
    };
    let control = quote_owned_builtin_continuation(&binding)
        .expect("exact compiled binding")
        .expect("compiled continuation quote");
    assert!(control > 0);
    let transport = OWNED_BUILTIN_FAILURE_WIRE_BYTES;
    let scratch = transport.checked_add(control).expect("finite quote");
    let request = OwnedBuiltinWorkRequest {
        schema_version: OWNED_BUILTIN_WORK_SCHEMA_VERSION,
        binding,
        arguments: vec![
            ValuePayload::Inline(Box::new(InlineValue::F64Bits(1.0f64.to_bits()))),
            ValuePayload::Inline(Box::new(InlineValue::F64Bits(1.0f64.to_bits()))),
        ],
        requested_outputs: 1,
        response: OwnedBuiltinResponseContract {
            dense: vec![OwnedBuiltinDenseOutputContract {
                shape: vec![1, 1],
                allowed_element_types: vec![ElementType::F64],
            }],
            max_wire_bytes: transport,
        },
        resources: ResourceRequest {
            cpu_millicores: 1000,
            memory_bytes: scratch + 64,
            scratch_bytes: scratch,
            max_wall_millis: 1000,
            max_artifact_bytes: 0,
            max_egress_bytes: 0,
            max_relay_bytes: 0,
            accelerators: Vec::new(),
            required_capabilities: BTreeSet::from([Capability::BrowserWorker]),
        },
        transport_scratch_bytes: transport,
        control_scratch_bytes: control,
        assignment: None,
    };
    admit_owned_builtin_work(&request).expect("real compiled quote admits ordinary work");

    let mut mismatched = request;
    mismatched.control_scratch_bytes += 1;
    mismatched.resources.scratch_bytes += 1;
    mismatched.resources.memory_bytes += 1;
    assert!(admit_owned_builtin_work(&mismatched).is_err());
}

#[test]
fn owned_worker_numerical_receipts_share_its_finite_job_ledger() {
    let ledger = ManagedHostEffectLedger::new_with_epoch(128, 1);
    let runtime = RuntimeContext::new(Rc::new(super::super::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(OwnedJobParallel(ledger.clone()))),
        );
    let first =
        HostAllocationReceipt::admit(Some(&runtime), HostAllocationPlan::new(96, 0).unwrap())
            .unwrap()
            .unwrap();
    assert!(
        HostAllocationReceipt::admit(Some(&runtime), HostAllocationPlan::new(64, 0).unwrap(),)
            .is_err()
    );
    drop(first);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}
