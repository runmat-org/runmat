//! waitfor on plot children (waitfor.html, R2026a: obj may be any graphics
//! object). Each committed scene edit is latched in the Axes pass and read
//! the way get reads it.
use super::*;
use crate::builtins::plotting::state::{
    close_figure, graphics_receiver_object, plot_child_graphics_receiver, select_figure,
    FigureHandle,
};
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::context::{
    ChildWaitRequest, GraphicsFlushRequest, NativeFigureWaitCompletion,
    RuntimeGraphicsFlushOperation, RuntimeGraphicsPresentationService,
};
use crate::execution::RuntimeExecutionService;
use runmat_value::Tensor;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll};

struct ChildHost;

impl RuntimeGraphicsPresentationService for ChildHost {
    fn flush(&self, _: GraphicsFlushRequest) -> Pin<Box<dyn RuntimeGraphicsFlushOperation>> {
        panic!("a plot child wait must not open or present a window")
    }

    fn prepare_native_child_wait<'a>(
        &'a self,
        runtime: &'a RuntimeContext,
        request: ChildWaitRequest,
    ) -> Result<NativeFigureWaitCompletion<'a>, RuntimeError> {
        let (parent, scene) = request.parent_scene();
        assert!(super::super::state::figure_scene_is_current(parent, scene));
        request.check(runtime)?;
        Ok(Box::pin(async move { request.observe(runtime).await }))
    }
}

type Wait<'a> = Pin<Box<dyn Future<Output = BuiltinResult<FigureWaitOutcome>> + 'a>>;

fn start<'a>(runtime: &'a RuntimeContext, args: &[Value]) -> Wait<'a> {
    let arguments = BuiltinArguments::from_borrowed(args, Some(runtime)).unwrap();
    Box::pin(runtime.wait_for_selected_child_arguments(arguments))
}

/// `get` may read line data back asynchronously, so one poll can be
/// pending while a latched commit is still being read. Poll until the wait
/// settles or a bounded number of polls pass.
fn settle(wait: &mut Wait<'_>) -> Poll<BuiltinResult<FigureWaitOutcome>> {
    let waker = futures::task::noop_waker();
    let cx = &mut Context::from_waker(&waker);
    for _ in 0..10_000 {
        if let Poll::Ready(result) = wait.as_mut().poll(cx) {
            return Poll::Ready(result);
        }
        std::thread::yield_now();
    }
    Poll::Pending
}

fn row(values: &[f64]) -> Value {
    Value::Tensor(Tensor::new(values.to_vec(), vec![1, values.len()]).unwrap())
}

#[test]
fn plot_child_waits_latch_committed_values_and_end_on_delete() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    let figure = FigureHandle::from(745);
    select_figure(figure);
    let base = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let ports = base
        .service_ports()
        .clone()
        .with_graphics_presentation(Rc::new(ChildHost));
    let runtime = base.with_service_ports(ports);
    let id = futures::executor::block_on(crate::builtins::plotting::plot::plot_builtin(vec![
        row(&[1.0, 2.0]),
        row(&[3.0, 4.0]),
    ]))
    .unwrap();
    let line = graphics_receiver_object(
        plot_child_graphics_receiver(id as u64)
            .unwrap()
            .expect("plot issues its line receiver"),
    )
    .unwrap()
    .unwrap();
    let set = |name: &str, value: Value| {
        let args = [Value::string(name), value];
        futures::executor::block_on(
            super::super::properties::set_receiver_properties_with_runtime(
                Some(&runtime),
                &line,
                crate::call::FunctionArgumentView::from_slice(&args),
                "set",
            ),
        )
        .unwrap();
    };

    // A value that already matches returns at once, as for Figure waits.
    assert!(matches!(
        settle(&mut start(
            &runtime,
            &[line.clone(), Value::string("YData"), row(&[3.0, 4.0])]
        )),
        Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
    ));
    let mut changed = start(&runtime, &[line.clone(), Value::string("YData")]);
    let mut equal = start(
        &runtime,
        &[line.clone(), Value::string(" ydata "), row(&[5.0, 6.0])],
    );
    let mut width = start(
        &runtime,
        &[line.clone(), Value::string("LineWidth"), Value::Num(3.0)],
    );
    let mut until_delete = start(&runtime, std::slice::from_ref(&line));
    // waitfor.html: an invalid property name keeps execution blocked.
    let mut invalid = start(&runtime, &[line.clone(), Value::string("NoSuchProperty")]);
    for wait in [
        &mut changed,
        &mut equal,
        &mut width,
        &mut until_delete,
        &mut invalid,
    ] {
        assert!(settle(wait).is_pending());
    }

    // The matching YData lasts for one commit only; the wait still ends.
    set("YData", row(&[5.0, 6.0]));
    set("YData", row(&[3.0, 4.0]));
    assert!(matches!(
        settle(&mut changed),
        Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
    ));
    assert!(matches!(
        settle(&mut equal),
        Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
    ));
    assert!(settle(&mut width).is_pending());
    set("LineWidth", Value::Num(3.0));
    assert!(matches!(
        settle(&mut width),
        Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
    ));
    assert!(settle(&mut until_delete).is_pending());
    assert!(settle(&mut invalid).is_pending());

    // Cancelling the run (Ctrl-C, stop, run cancel) ends a blocked wait.
    let cancel = runmat_execution::CancellationSource::new();
    let cancellable = runtime.clone().with_cancellation_token(cancel.token());
    let mut cancelled = start(
        &cancellable,
        &[
            line.clone(),
            Value::string("NoSuchProperty"),
            Value::Num(1.0),
        ],
    );
    assert!(settle(&mut cancelled).is_pending());
    cancel.cancel(runmat_execution::CancellationReason::User);
    assert!(matches!(settle(&mut cancelled), Poll::Ready(Err(_))));

    futures::executor::block_on(crate::call_builtin_async_with_outputs_in_context(
        &runtime,
        "delete",
        std::slice::from_ref(&line),
        0,
    ))
    .unwrap();
    for wait in [&mut until_delete, &mut invalid] {
        assert!(matches!(
            settle(wait),
            Poll::Ready(Ok(FigureWaitOutcome::Retired))
        ));
    }
    close_figure(Some(figure)).unwrap();
}
