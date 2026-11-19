use super::*;
use crate::context::{
    host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
    RuntimeParallelService, RuntimeServicePorts,
};
use futures::executor::block_on;
use runmat_execution::{CancellationReason, CancellationSource};
use runmat_value::{CellArray, HandleRef, ObjectInstance};
use std::{cell::Cell, rc::Rc};

struct Policy {
    original: ManagedHostEffectLedger,
    replacement: ManagedHostEffectLedger,
    switch: Cell<bool>,
}

impl RuntimeParallelService for Policy {
    fn supports(&self, _: ParallelCapability) -> bool {
        false
    }

    fn placement_resources(&self) -> RuntimeParallelResources {
        let snapshot = self.managed_host_effect_ledger().unwrap().snapshot();
        RuntimeParallelResources {
            memory_available_bytes: Some(snapshot.free_bytes()),
            epoch: snapshot.epoch,
            ..Default::default()
        }
    }

    fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
        Some(if self.switch.get() {
            self.replacement.clone()
        } else {
            self.original.clone()
        })
    }
}

fn runtime(bytes: u64) -> (RuntimeContext, Rc<Policy>, CancellationSource) {
    let policy = Rc::new(Policy {
        original: ManagedHostEffectLedger::new(bytes),
        replacement: ManagedHostEffectLedger::new(bytes),
        switch: Cell::new(false),
    });
    let cancellation = CancellationSource::new();
    let runtime = RuntimeContext::with_cancellation(
        Rc::new(crate::execution::RuntimeExecutionService::new()),
        cancellation.token(),
    )
    .with_service_ports(RuntimeServicePorts::default().with_parallel(policy.clone()));
    (runtime, policy, cancellation)
}

#[test]
fn finite_mat_preflight_preserves_ordinary_saves_and_fences_refundable_scratch() {
    runmat_gc::gc_test_context(|| {
        let (selected, policy, cancellation) = runtime(1 << 20);
        let ordinary = Value::Cell(CellArray::new(vec![Value::Num(4.0)], 1, 1).unwrap());
        {
            let _active = selected.enter();
            let entries = [("ordinary".into(), ordinary.clone())];
            let bytes =
                block_on(crate::builtins::io::mat::save::encode_workspace_to_mat_bytes(&entries))
                    .expect("a finite ordinary aggregate remains writable");
            assert!(bytes.starts_with(b"MATLAB 5.0 MAT-file"));
        }

        // More than one work quantum, with repeated GC edges and actual index
        // growth. The source roots outlive each cooperative inspection.
        let roots = (0..24)
            .map(|_| {
                runmat_gc::gc_allocate_rooted(Value::Object(ObjectInstance::new(
                    "MatPreflightFixture",
                )))
                .unwrap()
            })
            .collect::<Vec<_>>();
        let values = (0..600)
            .map(|index| {
                Value::HandleObject(HandleRef {
                    class_name: "MatPreflightFixture".into(),
                    target: roots[index % roots.len()].handle(),
                    valid: true,
                })
            })
            .collect();
        let source = Value::Cell(CellArray::new(values, 600, 1).unwrap());
        let preflight = MatDeferredPreflight::capture(Some(&selected)).unwrap();
        let mut charged = 0;
        let mut chunks = 0;
        block_on(preflight.inspect_with(&source, async |work| {
            if work > 0 {
                chunks += 1;
                charged = charged.max(policy.original.snapshot().live_reserved_bytes);
            }
            Ok(())
        }))
        .unwrap();
        assert!(charged > 0 && chunks > 1);
        assert_eq!(policy.original.snapshot().live_reserved_bytes, 0);

        let error = block_on(preflight.inspect_with(&source, async |work| {
            if work == 8 {
                policy.switch.set(true);
            }
            Ok(())
        }));
        assert!(
            error.is_err(),
            "a live replacement ledger is not the original"
        );
        assert_eq!(policy.original.snapshot().live_reserved_bytes, 0);
        assert_eq!(policy.replacement.snapshot().live_reserved_bytes, 0);
        policy.switch.set(false);

        let error = block_on(preflight.inspect_with(&source, async |work| {
            if work == 8 {
                cancellation.cancel(CancellationReason::User);
            }
            Ok(())
        }))
        .unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
        assert_eq!(policy.original.snapshot().live_reserved_bytes, 0);

        let (tiny, tight, _) = runtime(1);
        let refused = MatDeferredPreflight::capture(Some(&tiny)).unwrap();
        let error = block_on(refused.inspect(&ordinary)).unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:tall:PersistenceInspection")
        );
        assert_eq!(tight.original.snapshot().live_reserved_bytes, 0);
    });
}
