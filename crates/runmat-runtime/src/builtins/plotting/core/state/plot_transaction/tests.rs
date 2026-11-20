use super::*;
use runmat_plot::plots::LinePlot;
use std::cell::Cell;

fn line(y: f64) -> LinePlot {
    LinePlot::new(vec![0., 1.], vec![y, y + 1.]).unwrap()
}

fn target(handle: FigureHandle) -> PreparedPlotTarget {
    PreparedPlotTarget::prepare(
        resolve_axes_target(PropertyMutationTarget::alias(), Some((handle, 0))).unwrap(),
        false,
    )
    .unwrap()
}

fn surface(z: f64) -> runmat_plot::plots::surface::SurfacePlot {
    runmat_plot::plots::surface::SurfacePlot::from_coordinate_grids(
        vec![vec![0., 0.], vec![1., 1.]],
        vec![vec![0., 1.], vec![0., 1.]],
        vec![vec![z; 2]; 2],
    )
    .unwrap()
}

#[test]
fn native_surface_batch_roots_outputs_and_installs_all_children_before_one_handoff() {
    use crate::context::{
        GraphicsFlushRequest, GraphicsSceneStaging, RuntimeContext, RuntimeGraphicsFlushOperation,
        RuntimeGraphicsPresentationService, RuntimeServicePorts,
    };
    use std::rc::Rc;
    struct Host {
        calls: Cell<usize>,
        children: RefCell<Vec<GraphicsReceiverRef>>,
    }
    impl RuntimeGraphicsPresentationService for Host {
        fn flush(
            &self,
            _: GraphicsFlushRequest,
        ) -> std::pin::Pin<Box<dyn RuntimeGraphicsFlushOperation>> {
            panic!("staging must not flush");
        }
        fn stage_scene(
            &self,
            _: GraphicsReceiverRef,
        ) -> Result<GraphicsSceneStaging, RuntimeError> {
            for receiver in self.children.borrow().iter() {
                assert_eq!(
                    graphics_receiver_class(receiver),
                    Some(runmat_types::standard::GRAPHICS_SURFACE)
                );
            }
            self.calls.set(self.calls.get() + 1);
            Ok(GraphicsSceneStaging::DeferredToFlush)
        }
    }
    runmat_gc::gc_test_context(|| {
        let _guard = crate::builtins::plotting::tests::lock_plot_registry();
        reset_plot_state();
        let host = Rc::new(Host {
            calls: Cell::new(0),
            children: RefCell::new(Vec::new()),
        });
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default().with_graphics_presentation(host.clone()),
                );
        let _selected = runtime.enter();
        let mut figure = Figure::new();
        let old_plot = figure.add_line_plot(line(10.));
        let handle = import_figure(figure);
        let old_child = register_line_handle(handle, 0, old_plot);
        let old_receiver = plot_child_graphics_receiver(old_child as u64)
            .unwrap()
            .unwrap();
        let target = target(handle);
        let before = current_figure_revision(handle).unwrap();
        let batch = target
            .prepare_surfaces(
                Some(&runtime),
                "slice",
                vec![surface(2.), surface(3.)],
                vec![2, 1],
            )
            .unwrap();
        let receivers = batch.pending_receivers();
        let handles = batch.pending_handles();
        assert!(receivers
            .iter()
            .all(|receiver| !graphics_receiver_valid(receiver)));
        assert!(graphics_receiver_valid(&old_receiver));
        assert_eq!(current_figure_revision(handle), Some(before));
        assert_eq!(clone_figure(handle).unwrap().len(), 1);
        runmat_gc::gc_collect_major().unwrap();
        assert!(handles
            .iter()
            .all(|handle| runmat_gc::gc_with_value(handle, |_| ()).is_ok()));
        *host.children.borrow_mut() = receivers.clone();
        host.calls.set(0);
        let output = batch
            .render_checked(PlotRenderOptions::default(), || Ok(()))
            .unwrap();
        assert_eq!(host.calls.get(), 1);
        assert_eq!(
            current_figure_revision(handle),
            Some(before.wrapping_add(1))
        );
        assert_eq!(clone_figure(handle).unwrap().len(), 2);
        assert!(!graphics_receiver_valid(&old_receiver));
        let runmat_value::Value::ObjectArray(array) = output.value() else {
            panic!("Surface array");
        };
        assert_eq!(array.shape(), &[2, 1]);
        for (index, receiver) in receivers.iter().enumerate() {
            let GraphicsReceiverKind::PlotChild { id } = receiver.kind() else {
                panic!("child identity");
            };
            assert_eq!(
                plot_child_handle_snapshot(id as f64).unwrap().plot_index(),
                Some(index)
            );
            assert_eq!(
                graphics_receiver::graphics_receiver_object(receiver.clone()).unwrap(),
                Some(array.data()[index].clone())
            );
        }
        runmat_gc::gc_collect_major().unwrap();
        assert!(handles
            .iter()
            .all(|handle| runmat_gc::gc_with_value(handle, |_| ()).is_ok()));
        drop(output);
        runmat_gc::gc_collect_major().unwrap();
        assert!(handles
            .iter()
            .all(|handle| runmat_gc::gc_with_value(handle, |_| ()).is_ok()));
        clear_figure(Some(handle)).unwrap();
        runmat_gc::gc_collect_major().unwrap();
        assert!(handles
            .iter()
            .all(|handle| runmat_gc::gc_with_value(handle, |_| ()).is_err()));
    });
}

#[test]
fn native_surface_batch_cancellation_and_stale_axes_do_not_publish_pending_receivers() {
    use runmat_execution::{cancellation::CancellationSource, CancellationReason};
    use std::rc::Rc;
    runmat_gc::gc_test_context(|| {
        let _guard = crate::builtins::plotting::tests::lock_plot_registry();
        reset_plot_state();
        let source = CancellationSource::new();
        let runtime = crate::context::RuntimeContext::new(Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ))
        .with_cancellation_token(source.token());
        let mut figure = Figure::new();
        figure.set_visible(false);
        let old_plot = figure.add_line_plot(line(10.));
        let handle = import_figure(figure);
        let old_child = register_line_handle(handle, 0, old_plot);
        let target = target(handle);
        let before = current_figure_revision(handle);
        assert!(target
            .prepare_surfaces(None, "slice", vec![surface(2.)], vec![2, 1])
            .is_err());
        let cancelled = target
            .prepare_surfaces(Some(&runtime), "slice", vec![surface(2.)], vec![1, 1])
            .unwrap();
        let original_work = crate::builtins::plotting::coordinate_admission::CoordinateWork::admit(
            Some(&runtime),
            "slice",
        )
        .unwrap();
        let independently_staged = target
            .prepare_surfaces(None, "slice", vec![surface(3.)], vec![1, 1])
            .unwrap();
        let mut receivers = cancelled.pending_receivers();
        receivers.extend(independently_staged.pending_receivers());
        let mut handles = cancelled.pending_handles();
        handles.extend(independently_staged.pending_handles());
        source.cancel(CancellationReason::User);
        assert!(independently_staged
            .render_checked(PlotRenderOptions::default(), || original_work.check())
            .is_err());
        assert!(cancelled
            .render_checked(PlotRenderOptions::default(), || Ok(()))
            .is_err());
        assert_eq!(current_figure_revision(handle), before);
        assert_eq!(clone_figure(handle).unwrap().len(), 1);
        assert!(plot_child_handle_snapshot(old_child).is_ok());
        assert!(receivers
            .iter()
            .all(|receiver| !graphics_receiver_valid(receiver)));
        runmat_gc::gc_collect_major().unwrap();
        assert!(handles
            .iter()
            .all(|handle| runmat_gc::gc_with_value(handle, |_| ()).is_err()));

        let stale = target
            .prepare_surfaces(None, "slice", vec![surface(3.)], vec![1, 1])
            .unwrap();
        let receivers = stale.pending_receivers();
        let handles = stale.pending_handles();
        close_figure(Some(handle)).unwrap();
        let replacement = new_figure_handle();
        let before = current_figure_revision(replacement);
        assert!(stale
            .render_checked(PlotRenderOptions::default(), || Ok(()))
            .is_err());
        assert_eq!(current_figure_revision(replacement), before);
        assert_eq!(clone_figure(replacement).unwrap().len(), 0);
        assert!(receivers
            .iter()
            .all(|receiver| !graphics_receiver_valid(receiver)));
        runmat_gc::gc_collect_major().unwrap();
        assert!(handles
            .iter()
            .all(|handle| runmat_gc::gc_with_value(handle, |_| ()).is_err()));
    });
}

#[test]
fn prepared_plot_rejection_and_capacity_failure_preserve_scene_and_children() {
    let _guard = crate::builtins::plotting::tests::lock_plot_registry();
    reset_plot_state();
    let mut figure = Figure::new();
    figure.set_visible(false);
    figure.set_subplot_grid(1, 2);
    figure.set_axes_title(0, "original");
    let plot = figure.add_line_plot_on_axes(line(10.), 0);
    let handle = import_figure(figure);
    // Import initializes Runtime selection separately from the render model.
    select_axes_for_figure(handle, 1).unwrap();
    assert_eq!(current_axes_state().active_index, 1);
    let child = register_line_handle(handle, 0, plot);
    let receiver = plot_child_graphics_receiver(child as u64).unwrap().unwrap();
    let target = target(handle);
    let before = current_figure_revision(handle);
    let applied = Cell::new(false);

    let error = target.render_prepared(
        None,
        "plot",
        PlotRenderOptions {
            title: "replacement",
            ..Default::default()
        },
        2,
        vec![line(20.), line(30.)],
        |figure, axes, prepared| {
            assert_eq!(axes, 0);
            assert_eq!(figure.len(), 1);
            assert_eq!(prepared.len(), 2);
            Err(crate::build_runtime_error("batch data rejected").build())
        },
        |_, _, _| applied.set(true),
    );
    assert!(error.is_err());
    assert!(!applied.get());
    assert_eq!(current_figure_revision(handle), before);
    assert_eq!(current_axes_state().active_index, 1);
    assert_eq!(
        clone_figure(handle)
            .unwrap()
            .axes_metadata(0)
            .unwrap()
            .title
            .as_deref(),
        Some("original")
    );
    assert!(graphics_receiver_valid(&receiver));
    assert_eq!(
        plot_child_handle_snapshot(child).unwrap().plot_index(),
        Some(plot)
    );

    let error = target.render_prepared(
        None,
        "plot",
        PlotRenderOptions::default(),
        usize::MAX,
        (),
        |_, _, _| Ok(()),
        |_, _, ()| applied.set(true),
    );
    assert!(error.is_err());
    assert!(!applied.get());
    assert_eq!(current_figure_revision(handle), before);
    assert_eq!(current_axes_state().active_index, 1);
    assert_eq!(clone_figure(handle).unwrap().len(), 1);
    assert!(graphics_receiver_valid(&receiver));
}

#[test]
fn prepared_plot_commits_one_batch_and_rejects_retired_target_before_validation() {
    let _guard = crate::builtins::plotting::tests::lock_plot_registry();
    reset_plot_state();
    let mut figure = Figure::new();
    figure.set_visible(false);
    let plot = figure.add_line_plot_on_axes(line(10.), 0);
    let handle = import_figure(figure);
    let child = register_line_handle(handle, 0, plot);
    let target = target(handle);
    let before = current_figure_revision(handle).unwrap();
    target
        .render_prepared(
            None,
            "plot",
            PlotRenderOptions::default(),
            2,
            vec![line(20.), line(30.)],
            |_, axes, _| {
                assert_eq!(axes, 0);
                Ok(())
            },
            |figure, axes, lines| {
                for line in lines {
                    figure.add_line_plot_on_axes(line, axes);
                }
            },
        )
        .unwrap();
    assert_eq!(
        current_figure_revision(handle),
        Some(before.wrapping_add(1))
    );
    assert_eq!(clone_figure(handle).unwrap().len(), 2);
    assert!(plot_child_handle_snapshot(child).is_err());

    close_figure(Some(handle)).unwrap();
    let replacement = new_figure_handle();
    let validated = Cell::new(false);
    let result = target.render_prepared(
        None,
        "plot",
        PlotRenderOptions::default(),
        1,
        line(40.),
        |_, _, _| {
            validated.set(true);
            Ok(())
        },
        |figure, axes, line| {
            figure.add_line_plot_on_axes(line, axes);
        },
    );
    assert!(result.is_err());
    assert!(!validated.get());
    assert_eq!(current_figure_handle(), replacement);
    assert_eq!(clone_figure(replacement).unwrap().len(), 0);
}
