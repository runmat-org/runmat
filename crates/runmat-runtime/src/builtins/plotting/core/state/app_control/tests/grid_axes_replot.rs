//! An app callback that re-plots into grid-hosted UIAxes, as the
//! board-thermal-explorer example's Colormap pop-up does, leaves each axes
//! in its grid cell with its own content and font sizes.

use super::*;
use runmat_plot::plots::app_grid::AppGridPlacement;
use runmat_value::Tensor;

fn row(values: &[f64]) -> Value {
    Value::Tensor(Tensor::new(values.to_vec(), vec![1, values.len()]).unwrap())
}

fn field() -> Value {
    Value::Tensor(
        Tensor::new(
            vec![20.0, 30.0, 25.0, 40.0, 80.0, 45.0, 30.0, 50.0, 35.0],
            vec![3, 3],
        )
        .unwrap(),
    )
}

const SECTION_X: [f64; 4] = [0.0, 40.0, 80.0, 120.0];
const SECTION_T: [f64; 4] = [30.0, 90.0, 60.0, 35.0];

async fn call(runtime: &RuntimeContext, name: &str, args: &[Value], outputs: usize) -> Value {
    crate::call_builtin_async_with_outputs_in_context(runtime, name, args, outputs)
        .await
        .unwrap_or_else(|error| panic!("{name}: {error:?}"))
        .value()
        .clone()
}

/// The plotting half of `solveBoard`: surf, contourf with a colorbar, and a
/// section line with a dashed limit drawn under `hold on` / `hold off`.
/// Returns the section line.
async fn solve_board(runtime: &RuntimeContext, axes: &[Value; 3], colormap: &str) -> Value {
    let [ax3, ax2, ax1] = axes;
    call(runtime, "surf", &[ax3.clone(), field()], 1).await;
    call(
        runtime,
        "colormap",
        &[ax3.clone(), Value::from(colormap)],
        0,
    )
    .await;
    call(
        runtime,
        "title",
        &[ax3.clone(), Value::from("Board temperature")],
        0,
    )
    .await;
    call(
        runtime,
        "contourf",
        &[ax2.clone(), field(), Value::Num(5.0)],
        0,
    )
    .await;
    call(
        runtime,
        "colormap",
        &[ax2.clone(), Value::from(colormap)],
        0,
    )
    .await;
    call(runtime, "colorbar", std::slice::from_ref(ax2), 0).await;
    call(
        runtime,
        "title",
        &[ax2.clone(), Value::from("Isotherms")],
        0,
    )
    .await;
    let line = call(
        runtime,
        "plot",
        &[
            ax1.clone(),
            row(&SECTION_X),
            row(&SECTION_T),
            Value::from("LineWidth"),
            Value::Num(2.0),
        ],
        1,
    )
    .await;
    call(runtime, "hold", &[ax1.clone(), Value::from("on")], 0).await;
    call(
        runtime,
        "plot",
        &[
            ax1.clone(),
            row(&[0.0, 120.0]),
            row(&[105.0, 105.0]),
            Value::from("--"),
        ],
        1,
    )
    .await;
    call(runtime, "hold", &[ax1.clone(), Value::from("off")], 0).await;
    call(
        runtime,
        "title",
        &[ax1.clone(), Value::from("Section at y = 45 mm")],
        0,
    )
    .await;
    line
}

#[derive(Debug, PartialEq)]
struct AxesLayout {
    placement: Option<AppGridPlacement>,
    position: [f64; 4],
    units: String,
    font_sizes: [Option<f32>; 4],
    colorbar: bool,
}

fn layout(handle: FigureHandle, index: usize) -> AxesLayout {
    let guard = registry();
    let meta = guard.figures[&handle]
        .figure
        .axes_metadata(index)
        .expect("live axes")
        .clone();
    AxesLayout {
        placement: meta.app_grid_placement,
        position: meta.position,
        units: meta.units,
        font_sizes: [
            meta.axes_style.font_size,
            meta.title_style.font_size,
            meta.x_label_style.font_size,
            meta.y_label_style.font_size,
        ],
        colorbar: meta.colorbar_enabled,
    }
}

#[test]
fn a_callback_replot_keeps_grid_hosted_uiaxes_in_their_cells() {
    let _registry = lock_plot_test_registry();
    runmat_gc::gc_test_context(|| {
        reset_plot_state();
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let limit = std::num::NonZeroUsize::new(8).unwrap();
        let queue = RuntimeGraphicsCallbackQueue::new_for_selected(&runtime, limit, limit);
        let host = Rc::new(Host {
            lazy_surface: Some(Rc::new(LazySurface::default())),
            ..Host::default()
        });
        let runtime = runtime.with_service_ports(
            RuntimeServicePorts::default()
                .with_graphics_presentation(host.clone())
                .with_graphics_callback_queue(queue.downgrade()),
        );
        let _scope = runtime.enter();
        let run =
            |name: &str, args: &[Value]| futures::executor::block_on(call(&runtime, name, args, 1));

        let figure = run(
            "uifigure",
            &[Value::from("Position"), row(&[80.0, 80.0, 1280.0, 720.0])],
        );
        let plots = futures::executor::block_on(create_grid_layout(
            &runtime,
            FunctionArgumentView::from_slice(&[
                row(&[2.0, 2.0]),
                Value::from("Parent"),
                figure.clone(),
            ]),
        ))
        .unwrap()
        .value()
        .clone();
        let new_axes = || {
            futures::executor::block_on(crate::builtins::plotting::uiaxes::uiaxes_builtin(
                Some(runtime.clone()),
                crate::call::BuiltinArguments::from_borrowed(
                    std::slice::from_ref(&plots),
                    Some(&runtime),
                )
                .unwrap(),
            ))
            .unwrap()
            .value()
            .clone()
        };
        let ax3 = new_axes();
        {
            use crate::object::resolve::{
                load_member_with_context, store_member_traced_in_context,
            };
            let options = futures::executor::block_on(load_member_with_context(
                Some(&runtime),
                ax3.clone(),
                "Layout".into(),
                false,
                None,
            ))
            .unwrap();
            futures::executor::block_on(store_member_traced_in_context(
                &runtime,
                options.value().clone(),
                "Column".into(),
                row(&[1.0, 2.0]),
                None,
            ))
            .unwrap();
        }
        let ax2 = new_axes();
        let ax1 = new_axes();
        let axes = [ax3, ax2, ax1];
        let handle = selected(&figure).figure_handle();
        let indices = axes.clone().map(|value| {
            let GraphicsReceiverKind::Axes { index, .. } = selected(&value).receiver().kind()
            else {
                panic!("expected a UIAxes");
            };
            index
        });

        // The script's own first solve: the layout the owner sees is right.
        futures::executor::block_on(solve_board(&runtime, &axes, "hot"));
        let before = indices.map(|index| layout(handle, index));
        for (axes, cell) in
            before
                .iter()
                .zip([([1, 1], [1, 2]), ([2, 2], [1, 1]), ([2, 2], [2, 2])])
        {
            let placement = axes.placement.expect("each axes sits in a grid cell");
            assert_eq!((placement.cell.row, placement.cell.column), cell);
        }
        assert!(before[1].colorbar);

        // A control callback re-solves into the same axes, as the Colormap
        // pop-up's `update` callback does. The control sits beside the grid
        // so its gesture reaches the queue directly.
        let control = futures::executor::block_on(create(
            &runtime,
            &figure,
            AppControlFrame::defaults(1, AppControlKind::StateButton { value: true }),
        ))
        .unwrap()
        .value()
        .clone();
        let section = Rc::new(RefCell::new(None::<Value>));
        let ingress = attach_button_response(&runtime, &control, {
            let section = section.clone();
            let axes = axes.clone();
            Rc::new(move |callback, _event, _payload| {
                let section = section.clone();
                let axes = axes.clone();
                Box::pin(async move {
                    let line = solve_board(&callback, &axes, "turbo").await;
                    *section.borrow_mut() = Some(line);
                    Ok(GraphicsCallbackResult::Completed)
                })
            })
        })
        .unwrap();
        for _gesture in 0..2 {
            // Each re-solve publishes a new scene; select the control on it.
            let control_selection = selected(&control);
            let scene = {
                let guard = registry();
                control_selection
                    .validate(&guard)
                    .unwrap()
                    .scene_lease
                    .clone()
            };
            let receipt = ingress
                .request_bound(
                    GraphicsCallbackHostEvent {
                        figure: handle.as_u32(),
                        kind: GraphicsCallbackKind::AppButtonValueChanged,
                        position: None,
                    },
                    GraphicsCallbackRolePayload::AppButton {
                        figure: control_selection.figure_receiver().clone(),
                        scene,
                        control: control_selection.receiver().clone(),
                        choice: None,
                    },
                )
                .unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(receipt),
                Ok(GraphicsCallbackResult::Completed)
            );
            assert!(ingress.is_live());

            // Each axes keeps its cell, Position, Units, font sizes and colorbar.
            let after = indices.map(|index| layout(handle, index));
            assert_eq!(after, before);
            // The section keeps its line and its dashed limit line.
            let line = section.borrow().clone().expect("the callback ran");
            assert_eq!(run("get", &[line, Value::from("XData")]), row(&SECTION_X));
            let guard = registry();
            let figure = &guard.figures[&handle].figure;
            let section_plots = figure
                .plot_axes_indices()
                .iter()
                .filter(|&&index| index == indices[2])
                .count();
            assert_eq!(section_plots, 2, "section line and dashed limit line");
        }
    });
}
