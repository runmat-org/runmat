use super::*;
use runmat_value::{ExactHostAllocationReservation, Tensor};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

#[derive(Debug)]
struct Claim {
    live: Arc<AtomicUsize>,
    bytes: usize,
}

impl Drop for Claim {
    fn drop(&mut self) {
        self.live.fetch_sub(self.bytes, Ordering::SeqCst);
    }
}

impl ExactHostAllocationReservation for Claim {}

#[derive(Debug)]
struct Permit {
    live: Arc<AtomicUsize>,
    claims: Arc<AtomicUsize>,
}

impl ExactHostAllocationPermit for Permit {
    fn reserve_exact(
        &self,
        bytes: usize,
    ) -> Result<Arc<dyn ExactHostAllocationReservation>, ExactHostNumericAllocationError> {
        self.live.fetch_add(bytes, Ordering::SeqCst);
        self.claims.fetch_add(1, Ordering::SeqCst);
        Ok(Arc::new(Claim {
            live: self.live.clone(),
            bytes,
        }))
    }
}

#[test]
fn array_write_prepares_two_independent_shared_owners() {
    let gpu_owner = runmat_accelerate_api::test_support::TestAllocationOwner::new();
    let gpu_allocation = gpu_owner
        .allocate_zeroed(
            vec![1, 2],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .expect("fixture allocation");
    let values = [
        Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap()),
        Value::SparseTensor(
            runmat_value::SparseTensor::new(1, 2, vec![0, 1, 2], vec![0, 0], vec![1.0, 2.0])
                .unwrap(),
        ),
        Value::GpuTensor(gpu_allocation.handle.clone()),
    ];
    for value in values {
        let live = Arc::new(AtomicUsize::new(0));
        let claims = Arc::new(AtomicUsize::new(0));
        let permit = Permit {
            live: live.clone(),
            claims: claims.clone(),
        };
        let expected = PreparedWorkspaceWrite::requested_bytes("state", &value)
            .unwrap()
            .expect("supported value");
        let prepared = PreparedWorkspaceWrite::prepare(7, "state", &value, &permit)
            .unwrap()
            .expect("prepared write");
        assert_eq!(claims.load(Ordering::SeqCst), 2);
        assert_eq!(live.load(Ordering::SeqCst), expected);
        assert_eq!(prepared.slot(), 7);
        assert_eq!(prepared.name().as_str(), "state");
        assert_eq!(prepared.value().value(), &value);
        match (&value, prepared.value().value()) {
            (Value::Tensor(source), Value::Tensor(published)) => {
                assert_eq!(
                    source.as_f64_slice().unwrap().as_ptr(),
                    published.as_f64_slice().unwrap().as_ptr()
                );
            }
            (Value::SparseTensor(source), Value::SparseTensor(published)) => {
                assert!(source.col_ptrs.shares_allocation_with(&published.col_ptrs));
                assert!(source
                    .row_indices
                    .shares_allocation_with(&published.row_indices));
                assert!(source
                    .numeric_host_buffer()
                    .unwrap()
                    .shares_allocation_with(published.numeric_host_buffer().unwrap()));
            }
            (Value::GpuTensor(source), Value::GpuTensor(published)) => {
                assert_eq!(source.view_identity(), published.view_identity());
            }
            _ => {}
        }
        let alias = prepared.clone();
        assert!(prepared.name.shares_owner_with(&alias.name));
        assert!(prepared.value.shares_owner_with(&alias.value));
        assert_eq!(claims.load(Ordering::SeqCst), 2);
        drop(prepared);
        assert_eq!(live.load(Ordering::SeqCst), expected);
        drop(alias);
        assert_eq!(live.load(Ordering::SeqCst), 0);
    }
}

#[test]
fn unsupported_aggregate_declines_before_claiming_or_cloning() {
    let live = Arc::new(AtomicUsize::new(0));
    let claims = Arc::new(AtomicUsize::new(0));
    let permit = Permit {
        live: live.clone(),
        claims: claims.clone(),
    };
    let value = Value::String("requires an owned clone".into());
    assert_eq!(
        PreparedWorkspaceWrite::requested_bytes("text", &value).unwrap(),
        None
    );
    assert!(PreparedWorkspaceWrite::prepare(0, "text", &value, &permit)
        .unwrap()
        .is_none());
    assert_eq!(claims.load(Ordering::SeqCst), 0);
    assert_eq!(live.load(Ordering::SeqCst), 0);
}
