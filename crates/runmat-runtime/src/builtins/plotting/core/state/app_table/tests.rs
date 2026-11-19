use super::*;
use crate::call::BuiltinArguments;
use crate::context::{
    GraphicsCallbackReceipt, GraphicsFlushDisposition, GraphicsFlushReceipt, GraphicsFlushRequest,
    GraphicsPresentation, RuntimeGraphicsFlushOperation, RuntimeGraphicsPresentationService,
    RuntimeServicePorts,
};
use crate::execution::RuntimeExecutionService;
use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll};

#[derive(Default)]
struct Host {
    reject_before_commit: Cell<bool>,
    reject_presentation: Cell<bool>,
    admissions: Cell<u32>,
    presentations: Cell<u32>,
    expected_tables: Cell<usize>,
}

impl RuntimeGraphicsPresentationService for Host {
    fn flush(&self, _: GraphicsFlushRequest) -> Pin<Box<dyn RuntimeGraphicsFlushOperation>> {
        panic!("app table must use selected presentation");
    }

    fn admit_scene_update(&self, proposal: &RuntimeGraphicsSceneProposal) -> BuiltinResult<()> {
        assert!(graphics_receiver_valid(proposal.receiver()));
        assert!(proposal.retained_byte_upper_bound() > 0);
        self.admissions.set(self.admissions.get() + 1);
        if self.reject_before_commit.get() {
            return Err(error("test selected host refused admission"));
        }
        Ok(())
    }

    fn present_scene_update(
        &self,
        scene: RuntimeGraphicsScene,
    ) -> BuiltinResult<Pin<Box<dyn RuntimeGraphicsFlushOperation>>> {
        self.presentations.set(self.presentations.get() + 1);
        let tables = scene.figure().ui_tables();
        assert_eq!(tables.len(), self.expected_tables.get());
        if let Some(table) = tables.first() {
            assert_eq!(table.rows()[0][0], "18446744073709551615");
        }
        if self.reject_presentation.get() {
            return Err(error("test selected host refused presentation"));
        }
        Ok(Box::pin(Paint(false)))
    }
}

struct Paint(bool);

impl Future for Paint {
    type Output = BuiltinResult<GraphicsFlushReceipt>;

    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
        self.0 = true;
        Poll::Ready(Ok(GraphicsFlushReceipt {
            presentation: GraphicsPresentation::Presented,
            callbacks: GraphicsCallbackReceipt::Deferred,
        }))
    }
}

impl RuntimeGraphicsFlushOperation for Paint {
    fn disposition(&self) -> GraphicsFlushDisposition {
        if self.0 {
            GraphicsFlushDisposition::Published
        } else {
            GraphicsFlushDisposition::NotPublished
        }
    }

    fn abandon(self: Pin<&mut Self>) -> GraphicsFlushDisposition {
        self.disposition()
    }
}

#[test]
fn selected_table_publishes_exact_data_and_rolls_back_if_host_refuses() {
    let _registry = lock_plot_test_registry();
    runmat_gc::gc_test_context(|| {
        reset_plot_state();
        let host = Rc::new(Host::default());
        host.expected_tables.set(1);
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
            .with_service_ports(
                RuntimeServicePorts::default().with_graphics_presentation(host.clone()),
            );
        let _scope = runtime.enter();
        let parent = crate::builtins::plotting::uifigure::uifigure_builtin(
            Some(runtime.clone()),
            BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
        )
        .unwrap();
        let owner = current_figure_handle();
        let data = Value::Int(runmat_value::IntValue::U64(u64::MAX));
        let arguments = [parent.value().clone(), Value::from("Data"), data.clone()];
        let create_table = || {
            futures::executor::block_on(crate::builtins::table::builtins::uitable_builtin(
                Some(runtime.clone()),
                BuiltinArguments::from_borrowed(&arguments, Some(&runtime)).unwrap(),
            ))
        };

        host.reject_before_commit.set(true);
        assert!(create_table().is_err());
        assert_eq!(host.presentations.get(), 0);
        assert!(clone_figure(owner).unwrap().ui_tables().is_empty());

        host.reject_before_commit.set(false);
        host.reject_presentation.set(true);
        assert!(create_table().is_err());
        assert!(clone_figure(owner).unwrap().ui_tables().is_empty());

        host.reject_presentation.set(false);
        let table = create_table().unwrap();
        let selection =
            crate::builtins::plotting::properties::select_graphics_property(table.value(), "test")
                .unwrap()
                .unwrap();
        assert!(matches!(
            selection.receiver().kind(),
            GraphicsReceiverKind::UiTable { .. }
        ));
        assert_eq!(read_data(&selection, Some(&runtime), "get").unwrap(), data);
        assert_eq!(host.admissions.get(), 3);
        assert_eq!(host.presentations.get(), 2);

        let alias = table.value().clone();
        let delete = |target: &Value| {
            futures::executor::block_on(crate::call_builtin_async_with_outputs_in_context(
                &runtime,
                "delete",
                std::slice::from_ref(target),
                0,
            ))
        };
        host.reject_before_commit.set(true);
        assert!(delete(&alias).is_err());
        assert!(graphics_receiver_valid(selection.receiver()));
        assert_eq!(host.presentations.get(), 2);
        assert_eq!(clone_figure(owner).unwrap().ui_tables().len(), 1);
        host.reject_before_commit.set(false);
        host.expected_tables.set(0);
        assert!(delete(&alias).is_ok());
        assert_eq!(host.presentations.get(), 3);
        assert!(clone_figure(owner).unwrap().ui_tables().is_empty());
        assert!(!graphics_receiver_valid(selection.receiver()));
        assert!(read_data(&selection, Some(&runtime), "get").is_err());
        let Value::HandleObject(original) = table.value() else {
            panic!("expected native table handle");
        };
        assert!(!crate::is_handle_valid(original));

        host.expected_tables.set(1);
        let replacement = create_table().unwrap();
        let replacement = crate::builtins::plotting::properties::select_graphics_property(
            replacement.value(),
            "test",
        )
        .unwrap()
        .unwrap();
        assert_eq!(selection.receiver().kind(), replacement.receiver().kind());
        assert!(!selection.receiver().shares_lease(replacement.receiver()));
        assert!(delete(&alias).is_err());
        assert!(graphics_receiver_valid(replacement.receiver()));
        assert_eq!(host.presentations.get(), 4);
        clear_figure(Some(owner)).unwrap();
        assert!(!graphics_receiver_valid(replacement.receiver()));
        assert!(read_data(&replacement, Some(&runtime), "get").is_err());
        close_figure(Some(owner)).unwrap();
    });
}
