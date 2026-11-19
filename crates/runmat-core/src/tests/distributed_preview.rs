use std::cell::{Cell, RefCell};
use std::future::Future;
use std::rc::Rc;
use std::task::{Context, Poll};

use runmat_execution::{
    CancellationSource, DistributedPartitionLayout, DistributedShardSnapshot,
    DistributedValueHandle, PoolHandle, PoolSnapshot, SpmdTaskContext,
};
use runmat_runtime::context::{
    PortableConsoleHost, RuntimeCancellationScope, RuntimeContext, RuntimeDistributedCallRequest,
    RuntimeDistributedRetirement, RuntimeDistributedService, RuntimeDistributedSnapshot,
    RuntimeServiceFuture,
};
use runmat_runtime::execution::RootedValue;
use runmat_runtime::RuntimeError;
use runmat_types::{DistributedValueContract, DistributionScheme, LabRank};
use runmat_value::{
    IntegerStorage, SharedCompositeHandle, SharedDistributedHandle, Tensor, Value, ValueSequence,
};

type Pending<T> = RuntimeServiceFuture<Result<T, RuntimeError>>;

struct PendingPreview {
    polls: Rc<Cell<usize>>,
    rebind_on_ready: Option<CancellationSource>,
    replacement: Rc<RefCell<Option<RuntimeCancellationScope>>>,
}

macro_rules! unused_port {
    ($($name:ident($($arg:ident: $arg_ty:ty),*) -> $ret:ty;)+) => {$(
        fn $name(&self, $($arg: $arg_ty),*) -> $ret {
            unreachable!(concat!("unexpected distributed preview operation: ", stringify!($name)))
        }
    )+};
}

impl RuntimeDistributedService for PendingPreview {
    unused_port! {
        retire_pool(_pool: PoolHandle) -> Result<RuntimeDistributedRetirement, RuntimeError>;
        create(_contract: DistributedValueContract, _input: Value, _scheme: DistributionScheme, _pool: PoolSnapshot) -> Pending<DistributedValueHandle>;
        create_worker(_contract: DistributedValueContract, _input: Value, _scheme: DistributionScheme, _context: SpmdTaskContext) -> Pending<DistributedValueHandle>;
        build_worker(_contract: DistributedValueContract, _input: Value, _shape: Vec<u64>, _scheme: DistributionScheme, _layouts: Vec<DistributedPartitionLayout>, _context: SpmdTaskContext) -> Pending<DistributedValueHandle>;
        inspect(_handle: SharedDistributedHandle) -> Pending<RuntimeDistributedSnapshot>;
        export_local(_handle: SharedDistributedHandle, _rank: LabRank) -> Pending<DistributedShardSnapshot>;
        local_part(_handle: SharedDistributedHandle, _rank: LabRank) -> Pending<RootedValue>;
        materialize(_handle: SharedDistributedHandle) -> Pending<RootedValue>;
        redistribute(_handle: SharedDistributedHandle, _scheme: DistributionScheme) -> Pending<DistributedValueHandle>;
        invoke(_request: RuntimeDistributedCallRequest) -> Pending<ValueSequence>;
        composite_entry(_handle: SharedCompositeHandle, _rank: LabRank) -> Pending<Option<RootedValue>>;
    }

    fn preview_row_suffix(
        &self,
        runtime: RuntimeContext,
        _handle: SharedDistributedHandle,
        rows: usize,
    ) -> Pending<RootedValue> {
        assert_eq!(rows, 1);
        let polls = self.polls.clone();
        let rebind = self.rebind_on_ready.clone();
        let replacement = self.replacement.clone();
        Box::pin(std::future::poll_fn(move |cx| {
            polls.set(polls.get() + 1);
            if polls.get() == 1 {
                cx.waker().wake_by_ref();
                return Poll::Pending;
            }
            if let Some(rebind) = &rebind {
                *replacement.borrow_mut() = Some(runtime.scoped_cancellation_token(rebind.token()));
            }
            let value = Value::Tensor(
                Tensor::new_integer(IntegerStorage::U64(vec![7; 6]), vec![1, 3, 2]).unwrap(),
            );
            Poll::Ready(RootedValue::new(value).map_err(|cause| cause.into_runtime_error()))
        }))
    }
}

pub(super) fn assert_pending_preview_fence(
    runtime: &RuntimeContext,
    source: &SharedDistributedHandle,
) {
    for rebind_on_ready in [false, true] {
        let original = CancellationSource::new();
        let successor = CancellationSource::new();
        let polls = Rc::new(Cell::new(0));
        let replacement = Rc::new(RefCell::new(None));
        let service = Rc::new(PendingPreview {
            polls: polls.clone(),
            rebind_on_ready: rebind_on_ready.then(|| successor.clone()),
            replacement: replacement.clone(),
        });
        let host = Rc::new(
            PortableConsoleHost::new(runmat_execution::console::ConsoleLimits {
                max_records: 1,
                max_text_bytes: 4096,
            })
            .unwrap(),
        );
        let runtime = runtime
            .clone()
            .with_cancellation_token(original.token())
            .with_service_ports(
                runtime
                    .service_ports()
                    .clone()
                    .with_distributed(service)
                    .with_host(host.clone()),
            );
        let arguments = [Value::Distributed(source.clone()), Value::Num(1.0)];
        let mut call = std::pin::pin!(
            runmat_runtime::dispatcher::call_builtin_async_with_outputs_in_context(
                &runtime, "tail", &arguments, 0,
            )
        );
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(call.as_mut().poll(&mut cx).is_pending());
        assert_eq!(polls.get(), 1);
        if !rebind_on_ready {
            *replacement.borrow_mut() = Some(runtime.scoped_cancellation_token(successor.token()));
        }
        assert!(matches!(call.as_mut().poll(&mut cx), Poll::Ready(Err(_))));
        assert_eq!(polls.get(), if rebind_on_ready { 2 } else { 1 });
        assert!(!original.token().is_cancelled());
        assert!(!successor.token().is_cancelled());
        assert!(host.finish(true).unwrap().records().is_empty());
        drop(replacement.borrow_mut().take());
    }
}
