use super::*;
use crate::builtins::plotting::state;
use futures::executor::block_on;
use runmat_plot::plots::{Figure, PlotElement};

fn tensor(values: Vec<f64>, shape: Vec<usize>) -> Value {
    Value::Tensor(Tensor::new(values, shape).unwrap())
}
fn empty() -> Value {
    tensor(Vec::new(), vec![0, 0])
}
fn volume() -> Value {
    affine_volume(2, 3, 2)
}
fn affine_volume(ny: usize, nx: usize, nz: usize) -> Value {
    let mut values = Vec::new();
    for z in 1..=nz {
        for x in 1..=nx {
            for y in 1..=ny {
                values.push((x + 10 * y + 100 * z) as f64);
            }
        }
    }
    tensor(values, vec![ny, nx, nz])
}
fn cubic_impulse_volume() -> Value {
    // Same [Y,X,Z] dimensions and impulse as slice-r2026a-oracle.m.
    let mut values = vec![0.0_f32; 5 * 4 * 6];
    values[1 + 5 + 2 * 5 * 4] = 1.0;
    Value::Tensor(Tensor::from_f32(values, vec![5, 4, 6]).unwrap())
}
fn invoke(values: Vec<Value>) -> BuiltinResult<RootedValue> {
    block_on(slice_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(values),
    ))
}
fn display(values: Vec<Value>) -> BuiltinResult<RootedValue> {
    let _outputs = crate::output_count::push_output_count(Some(0)).unwrap();
    invoke(values)
}
fn hidden() -> state::FigureHandle {
    let mut figure = Figure::new();
    figure.set_visible(false);
    state::import_figure(figure)
}

#[test]
fn scalar_planes_interpolate_all_three_meshgrid_axes_and_return_native_surface() {
    runmat_gc::gc_test_context(|| {
        let _guard = crate::builtins::plotting::tests::lock_plot_registry();
        state::reset_plot_state();
        for (axis, expected, shape) in [
            (0, vec![111.25, 121.25, 211.25, 221.25], vec![2, 2]),
            (
                1,
                vec![113.5, 114.5, 115.5, 213.5, 214.5, 215.5],
                vec![3, 2],
            ),
            (2, vec![136., 146., 137., 147., 138., 148.], vec![2, 3]),
        ] {
            let handle = hidden();
            let mut args = vec![volume(), empty(), empty(), empty()];
            args[axis + 1] = Value::Num(1.25);
            let output = invoke(args).unwrap();
            let Value::HandleObject(object) = output.value() else {
                panic!("native Surface");
            };
            let receiver = runmat_gc::gc_with_value(&object.target, |value| match value {
                Value::Object(value) => value.graphics_receiver().cloned(),
                _ => None,
            })
            .unwrap()
            .unwrap();
            assert_eq!(
                state::graphics_receiver_class(&receiver),
                Some(runmat_types::standard::GRAPHICS_SURFACE)
            );
            let figure = state::clone_figure(handle).unwrap();
            let Some(PlotElement::Surface(surface)) = figure.plots().next() else {
                panic!("surface plot");
            };
            assert_eq!(surface.color_source().unwrap().materialize_f64(), expected);
            assert_eq!(surface.color_source().unwrap().shape(), shape);
        }
        let handle = hidden();
        invoke(vec![
            volume(),
            Value::Num(1.25),
            empty(),
            empty(),
            Value::from("nearest"),
        ])
        .unwrap();
        let figure = state::clone_figure(handle).unwrap();
        let Some(PlotElement::Surface(surface)) = figure.plots().next() else {
            panic!("surface plot");
        };
        assert_eq!(
            surface.color_source().unwrap().materialize_f64(),
            vec![111., 121., 211., 221.]
        );

        // The z/y sample knots isolate the x-axis stencil. The quarter
        // cells distinguish Keys's boundary rule from clamping and spline.
        for (x, expected) in [
            (1.25, 7. / 16.),
            (2.25, 111. / 128.),
            (3.75, -3. / 32.),
            (2., 1.),
        ] {
            let handle = hidden();
            let result = invoke(vec![
                cubic_impulse_volume(),
                Value::Num(x),
                empty(),
                empty(),
                Value::from("cubic"),
            ])
            .unwrap();
            assert!(matches!(result.value(), Value::HandleObject(_)));
            let figure = state::clone_figure(handle).unwrap();
            let Some(PlotElement::Surface(surface)) = figure.plots().next() else {
                panic!("cubic surface plot");
            };
            let color = surface.color_source().unwrap();
            assert!(matches!(
                color.storage(),
                runmat_value::NumericStorage::F32(_)
            ));
            assert_eq!(color.shape(), &[5, 6]);
            assert_eq!(color.materialize_f64()[1 + 2 * 5], expected);
        }

        // Slice widens its coordinate axes before passing them to the
        // interpolant. Those widened samples still have single rounding.
        let handle = hidden();
        let x: Vec<_> = (0..10).map(|i| (f64::from(i) / 10.0) as f32).collect();
        invoke(vec![
            Value::Tensor(Tensor::from_f32(x, vec![1, 10]).unwrap()),
            tensor(vec![1., 2., 3., 4.], vec![1, 4]),
            tensor(vec![1., 2., 3., 4.], vec![1, 4]),
            affine_volume(4, 10, 4),
            Value::Num(f64::from(0.2_f32)),
            empty(),
            empty(),
            Value::from("cubic"),
        ])
        .expect("uniform single-precision axis accepted through slice");
        let figure = state::clone_figure(handle).unwrap();
        let Some(PlotElement::Surface(surface)) = figure.plots().next() else {
            panic!("cubic surface using a rounded coordinate axis");
        };
        let color = surface.color_source().unwrap();
        assert_eq!(color.shape(), &[4, 4]);
        assert_eq!(color.materialize_f64()[0], 113.);
    });
}

#[test]
fn vector_selected_planes_stage_native_array_and_replace_scene_in_one_commit() {
    runmat_gc::gc_test_context(|| {
        let _guard = crate::builtins::plotting::tests::lock_plot_registry();
        state::reset_plot_state();
        for method in ["linear", "nearest", "cubic"] {
            let handle = hidden();
            let before = state::current_figure_revision(handle).unwrap();
            let staged = display(vec![
                if method == "cubic" {
                    affine_volume(5, 4, 6)
                } else {
                    volume()
                },
                tensor(vec![2.75, 1.25], vec![1, 2]),
                Value::Num(1.25),
                tensor(vec![1.75, 1.25], vec![2, 1]),
                Value::from(method),
            ])
            .unwrap();
            assert_eq!(
                state::current_figure_revision(handle),
                Some(before.wrapping_add(1))
            );
            let figure = state::clone_figure(handle).unwrap();
            assert_eq!(figure.len(), 5);
            let mut locations = Vec::new();
            for plot in figure.plots() {
                let PlotElement::Surface(surface) = plot else {
                    panic!("Surface plane");
                };
                let (x, y, z) = surface.source_data();
                let xyz = [
                    x.unwrap().materialize_f64(),
                    y.unwrap().materialize_f64(),
                    z.unwrap().materialize_f64(),
                ];
                let fixed = xyz
                    .iter()
                    .position(|axis| axis.iter().all(|value| *value == axis[0]))
                    .unwrap();
                locations.push((fixed, xyz[fixed][0]));
                let expected: Vec<_> = (0..xyz[0].len())
                    .map(|index| {
                        let value = |coordinate: f64| {
                            if method == "nearest" {
                                coordinate.round()
                            } else {
                                coordinate
                            }
                        };
                        value(xyz[0][index])
                            + 10. * value(xyz[1][index])
                            + 100. * value(xyz[2][index])
                    })
                    .collect();
                assert_eq!(surface.color_source().unwrap().materialize_f64(), expected);
            }
            // x, y, then z planes, each in the caller's order (MATLAB slice).
            assert_eq!(
                locations,
                [(0, 2.75), (0, 1.25), (1, 1.25), (2, 1.75), (2, 1.25)]
            );
            let Value::ObjectArray(array) = staged.value() else {
                panic!("native batch carrier");
            };
            assert_eq!(array.shape(), &[5, 1]);
            runmat_gc::gc_collect_major().unwrap();
            for (expected_index, value) in array.data().iter().enumerate() {
                let Value::HandleObject(object) = value else {
                    panic!("native Surface receiver");
                };
                let receiver = runmat_gc::gc_with_value(&object.target, |value| match value {
                    Value::Object(value) => value.graphics_receiver().cloned(),
                    _ => None,
                })
                .unwrap()
                .unwrap();
                assert_eq!(
                    state::graphics_receiver_class(&receiver),
                    Some(runmat_types::standard::GRAPHICS_SURFACE)
                );
                let runmat_value::GraphicsReceiverKind::PlotChild { id } = receiver.kind() else {
                    panic!("native child");
                };
                assert_eq!(
                    state::plot_child_handle_snapshot(id as f64)
                        .unwrap()
                        .plot_index(),
                    Some(expected_index),
                );
            }
        }
    });
}

#[test]
fn late_location_refusals_preserve_old_scene_and_receiver() {
    let _guard = crate::builtins::plotting::tests::lock_plot_registry();
    state::reset_plot_state();
    let mut figure = Figure::new();
    figure.set_visible(false);
    let index = figure
        .add_line_plot(runmat_plot::plots::LinePlot::new(vec![0., 1.], vec![2., 3.]).unwrap());
    let handle = state::import_figure(figure);
    let child = state::register_line_handle(handle, 0, index);
    let receiver = state::plot_child_graphics_receiver(child as u64)
        .unwrap()
        .unwrap();
    let before = state::current_figure_revision(handle);
    assert!(display(vec![
        volume(),
        tensor(vec![1.25, f64::NAN], vec![1, 2]),
        empty(),
        empty()
    ])
    .is_err());
    let x = tensor(vec![1., 2., 1., 2.], vec![2, 2]);
    let y = tensor(vec![1., 1., 2., 2.], vec![2, 2]);
    for z in [
        tensor(vec![1.25, 1.5, 1.75, f64::NAN], vec![2, 2]),
        tensor(vec![1.5; 6], vec![2, 3]),
    ] {
        let error = invoke(vec![volume(), x.clone(), y.clone(), z]).unwrap_err();
        assert!(matches!(
            error.gpu_gather_retry,
            crate::GpuGatherRetry::Never
        ));
    }
    // The volume is too short for cubic; the interpolant refuses before any
    // scene change.
    assert!(invoke(vec![
        volume(),
        x,
        y,
        tensor(vec![1.25, 1.5, 1.75, 2.25], vec![2, 2]),
        Value::from("cubic"),
    ])
    .is_err());
    assert_eq!(state::current_figure_revision(handle), before);
    assert_eq!(state::clone_figure(handle).unwrap().len(), 1);
    assert!(state::graphics_receiver_valid(&receiver));
    assert_eq!(
        state::plot_child_handle_snapshot(child)
            .unwrap()
            .plot_index(),
        Some(index)
    );
}

/// MATLAB returns one Surface per plane as a column, x planes first, then y
/// and z, and a location outside the volume interpolates to NaN color data
/// (interp3 with no extrapolation) instead of failing.
#[test]
fn assigned_multiplane_output_is_a_column_and_outside_planes_are_nan() {
    runmat_gc::gc_test_context(|| {
        let _guard = crate::builtins::plotting::tests::lock_plot_registry();
        state::reset_plot_state();
        let handle = hidden();
        let staged = {
            let _assigned = crate::output_count::push_output_count(Some(1)).unwrap();
            invoke(vec![
                volume(),
                tensor(vec![2.5, 0.5], vec![1, 2]),
                empty(),
                Value::Num(1.5),
            ])
            .unwrap()
        };
        let Value::ObjectArray(array) = staged.value() else {
            panic!("Surface column");
        };
        assert_eq!(array.shape(), &[3, 1]);
        let figure = state::clone_figure(handle).unwrap();
        let colors: Vec<Vec<f64>> = figure
            .plots()
            .map(|plot| {
                let PlotElement::Surface(surface) = plot else {
                    panic!("Surface plane");
                };
                surface.color_source().unwrap().materialize_f64()
            })
            .collect();
        assert_eq!(colors.len(), 3);
        // x = 2.5 is inside; x = 0.5 is left of the first column.
        assert!(colors[0].iter().all(|value| value.is_finite()));
        assert!(colors[1].iter().all(|value| value.is_nan()));
        // The z = 1.5 plane lies inside the volume.
        assert!(colors[2].iter().all(|value| value.is_finite()));
        // A general surface that leaves the volume is NaN only outside it.
        let x = tensor(vec![1., 2., 1., 2.], vec![2, 2]);
        let y = tensor(vec![1., 1., 2., 2.], vec![2, 2]);
        let z = tensor(vec![1.25, 1.5, 1.75, 9.], vec![2, 2]);
        let surface = {
            let _assigned = crate::output_count::push_output_count(Some(1)).unwrap();
            invoke(vec![volume(), x, y, z]).unwrap()
        };
        assert!(matches!(
            surface.value(),
            Value::HandleObject(_) | Value::ObjectArray(_)
        ));
        let figure = state::clone_figure(handle).unwrap();
        let PlotElement::Surface(general) = figure.plots().last().unwrap() else {
            panic!("general Surface");
        };
        let color = general.color_source().unwrap().materialize_f64();
        assert_eq!(color.iter().filter(|value| value.is_nan()).count(), 1);
        assert!(color[3].is_nan());
    });
}

#[test]
fn general_surface_uses_explicit_axes_and_preserves_single_color_data() {
    runmat_gc::gc_test_context(|| {
        let _guard = crate::builtins::plotting::tests::lock_plot_registry();
        state::reset_plot_state();
        let mut figure = Figure::new();
        figure.set_visible(false);
        figure.set_subplot_grid(1, 2);
        let handle = state::import_figure(figure);
        // Make the explicit target differ from Runtime's current axes.
        state::select_axes_for_figure(handle, 1).unwrap();
        assert_eq!(state::current_axes_state().active_index, 1);
        let axes = state::axes_graphics_receiver(handle, 0).unwrap().unwrap();
        let axes =
            RootedValue::new(state::graphics_receiver_object(axes).unwrap().unwrap()).unwrap();
        // A rectangular, nonplanar surface exercises every coordinate
        // matrix and distinguishes row-major from meshgrid storage.
        let x = Value::Tensor(
            Tensor::from_f32(vec![10., 15., 20., 10., 15., 20.], vec![2, 3]).unwrap(),
        );
        let y = tensor(vec![2., 4., 3., 2., 4., 3.], vec![2, 3]);
        let z = tensor(vec![100., 125., 150., 200., 175., 100.], vec![2, 3]);
        // V(y,x,z)=x+10*y+z, in [ny,nx,nz] storage.
        let values = vec![130., 150., 140., 160., 230., 250., 240., 260.];
        let output = invoke(vec![
            axes.value().clone(),
            tensor(vec![10., 20.], vec![1, 2]),
            tensor(vec![2., 4.], vec![2, 1]),
            tensor(vec![100., 200.], vec![1, 2]),
            Value::Tensor(Tensor::from_f32(values, vec![2, 2, 2]).unwrap()),
            x.clone(),
            y.clone(),
            z.clone(),
        ])
        .unwrap();
        assert!(matches!(output.value(), Value::HandleObject(_)));
        let figure = state::clone_figure(handle).unwrap();
        assert_eq!(figure.plot_axes_indices(), &[0]);
        let Some(PlotElement::Surface(surface)) = figure.plots().next() else {
            panic!("surface plot");
        };
        let color = surface.color_source().unwrap();
        assert!(matches!(
            color.storage(),
            runmat_value::NumericStorage::F32(_)
        ));
        assert_eq!(color.shape(), &[2, 3]);
        assert_eq!(
            color.materialize_f64(),
            vec![130., 180., 200., 230., 230., 150.]
        );
        let (actual_x, actual_y, actual_z) = surface.source_data();
        for (actual, expected) in [(actual_x, x), (actual_y, y), (actual_z, z)] {
            let Value::Tensor(expected) = expected else {
                unreachable!();
            };
            let actual = actual.unwrap();
            assert_eq!(actual.shape(), expected.shape());
            assert_eq!(actual.materialize_f64(), expected.materialize_f64());
            assert_eq!(
                matches!(actual.storage(), runmat_value::NumericStorage::F32(_)),
                expected.numeric_dtype() == runmat_value::NumericDType::F32,
            );
        }
        // Run all three cubic stencils at once, using the oracle's four
        // general-surface points and different uniform step sizes per axis.
        let result = invoke(vec![
            axes.value().clone(),
            tensor(vec![10., 12., 14., 16.], vec![1, 4]),
            tensor(vec![0., 0.25, 0.5, 0.75, 1.], vec![1, 5]),
            tensor(vec![-5., -4.5, -4., -3.5, -3., -2.5], vec![1, 6]),
            cubic_impulse_volume(),
            tensor(vec![10.5, 15.5, 12.5, 12.5], vec![2, 2]),
            tensor(vec![0.3125, 0.3125, 0.3125, 0.5625], vec![2, 2]),
            tensor(vec![-3.875; 4], vec![2, 2]),
            Value::from("cubic"),
        ])
        .unwrap();
        assert!(matches!(result.value(), Value::HandleObject(_)));
        let figure = state::clone_figure(handle).unwrap();
        let Some(PlotElement::Surface(surface)) = figure.plots().next() else {
            panic!("cubic surface plot");
        };
        let color = surface.color_source().unwrap();
        assert!(matches!(
            color.storage(),
            runmat_value::NumericStorage::F32(_)
        ));
        let inner = 111. / 128.;
        let neighbor = -9. / 128.;
        let expected: [f32; 4] = [
            (7. / 16.) * inner * inner,
            (-3. / 32.) * inner * inner,
            inner * inner * inner,
            inner * neighbor * inner,
        ];
        assert_eq!(color.materialize_f64(), expected.map(f64::from));

        invoke(vec![
            tensor(vec![10., 10., 20., 20., 10., 10., 20., 20.], vec![2, 2, 2]),
            tensor(vec![2., 4., 2., 4., 2., 4., 2., 4.], vec![2, 2, 2]),
            tensor(
                vec![100., 100., 100., 100., 200., 200., 200., 200.],
                vec![2, 2, 2],
            ),
            tensor(
                vec![130., 150., 140., 160., 230., 250., 240., 260.],
                vec![2, 2, 2],
            ),
            Value::Num(15.),
            empty(),
            empty(),
        ])
        .unwrap();
        let figure = state::clone_figure(handle).unwrap();
        let Some(PlotElement::Surface(surface)) = figure.plots().last() else {
            panic!("surface plot");
        };
        assert_eq!(
            surface.color_source().unwrap().materialize_f64(),
            vec![135., 155., 235., 255.]
        );

        // Decreasing X and Z map to the second and third volume dimensions.
        // Reverse only the interpolation grid; the plotted Z order stays intact.
        invoke(vec![
            axes.value().clone(),
            tensor(vec![20., 10.], vec![1, 2]),
            tensor(vec![2., 4.], vec![2, 1]),
            tensor(vec![200., 100.], vec![1, 2]),
            Value::Tensor(
                Tensor::from_f32(
                    vec![240., 260., 230., 250., 140., 160., 130., 150.],
                    vec![2, 2, 2],
                )
                .unwrap(),
            ),
            Value::Num(15.),
            empty(),
            empty(),
        ])
        .unwrap();
        let figure = state::clone_figure(handle).unwrap();
        let surface = figure
            .plots()
            .zip(figure.plot_axes_indices())
            .find_map(|(plot, axis)| match (plot, *axis) {
                (PlotElement::Surface(surface), 0) => Some(surface),
                _ => None,
            })
            .expect("surface in the explicit axes");
        assert!(matches!(
            surface.color_source().unwrap().storage(),
            runmat_value::NumericStorage::F32(_)
        ));
        assert_eq!(
            surface.color_source().unwrap().materialize_f64(),
            vec![235., 255., 135., 155.]
        );
        assert_eq!(
            surface.source_data().2.unwrap().materialize_f64(),
            vec![200., 200., 100., 100.]
        );
    });
}

#[test]
fn unsupported_slice_geometry_refuses_before_creating_or_clearing_a_scene() {
    let _guard = crate::builtins::plotting::tests::lock_plot_registry();
    state::reset_plot_state();
    for args in [
        vec![
            volume(),
            Value::Num(1.5),
            empty(),
            empty(),
            Value::from("cubic"),
        ],
        vec![
            tensor(vec![1., 2., 4., 7.], vec![1, 4]),
            tensor(vec![1., 2., 3., 4., 5.], vec![1, 5]),
            tensor(vec![1., 2., 3., 4., 5., 6.], vec![1, 6]),
            cubic_impulse_volume(),
            Value::Num(2.25),
            empty(),
            empty(),
            Value::from("cubic"),
        ],
    ] {
        let error = invoke(args).err().unwrap();
        assert!(matches!(
            error.gpu_gather_retry,
            crate::GpuGatherRetry::Never
        ));
        assert!(state::figure_handles().is_empty());
    }
    let handle = hidden();
    let before = state::current_figure_revision(handle);
    assert!(invoke(vec![volume(), Value::Num(f64::NAN), empty(), empty()]).is_err());
    assert_eq!(state::current_figure_revision(handle), before);
    assert_eq!(state::clone_figure(handle).unwrap().len(), 0);
}

#[test]
fn all_empty_locations_draw_nothing_and_return_an_empty_array() {
    runmat_gc::gc_test_context(|| {
        let _guard = crate::builtins::plotting::tests::lock_plot_registry();
        state::reset_plot_state();
        let handle = hidden();
        let output = invoke(vec![volume(), empty(), empty(), empty()]).unwrap();
        match output.value() {
            Value::Tensor(tensor) => assert_eq!(tensor.shape(), &[0, 0]),
            other => panic!("expected [], got {other:?}"),
        }
        assert_eq!(state::clone_figure(handle).unwrap().len(), 0);
    });
}

#[test]
fn axes_children_are_the_slice_planes_newest_first_without_label_text() {
    use crate::builtins::plotting::properties::{get_properties, PlotHandle};
    runmat_gc::gc_test_context(|| {
        let _guard = crate::builtins::plotting::tests::lock_plot_registry();
        state::reset_plot_state();
        let handle = hidden();
        // R2026a "slice through volume": three x planes and one z plane draw
        // four Surface children. Title, label and ruler text are axes
        // properties, so they are not among the Children.
        display(vec![
            affine_volume(3, 4, 3),
            tensor(vec![1.5, 2.5, 3.5], vec![1, 3]),
            empty(),
            Value::Num(2.0),
        ])
        .unwrap();
        let children = |property: &str| match get_properties(
            PlotHandle::Axes(handle, 0),
            Some(property),
            "get",
        )
        .unwrap()
        {
            Value::Tensor(children) => children.materialize_f64(),
            Value::Num(child) => vec![child],
            other => panic!("numeric Children, got {other:?}"),
        };
        let planes = children("Children");
        assert_eq!(planes.len(), 4);
        assert!(planes.windows(2).all(|pair| pair[0] > pair[1]));
        let figure = state::clone_figure(handle).unwrap();
        assert_eq!(figure.plots().count(), 4);
        assert_eq!(state::plot_child_handles_for_axes(handle, 0), planes);
        // A second slice without hold replaces the planes.
        display(vec![volume(), Value::Num(1.5), empty(), empty()]).unwrap();
        let replaced = children("children");
        assert_eq!(replaced.len(), 1);
        assert!(!planes.contains(&replaced[0]));
    });
}
