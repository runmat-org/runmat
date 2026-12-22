//! Handle count and order for the line-family constructors: one handle per created line, as an
//! n-by-1 column in creation order (MATLAB `h = plot(...)`), and legend entries in subset order.
use super::tests::setup_plot_tests;
use crate::builtins::common::test_support::builtin_arguments;
use crate::builtins::plotting::get::get_builtin;
use crate::builtins::plotting::{clear_figure, clone_figure, current_figure_handle};
use futures::executor::block_on;
use runmat_value::{Tensor, Value};

fn row(data: &[f64]) -> Value {
    Value::Tensor(Tensor::new(data.to_vec(), vec![1, data.len()]).unwrap())
}

fn matrix(rows: usize, cols: usize, data: &[f64]) -> Value {
    Value::Tensor(Tensor::new(data.to_vec(), vec![rows, cols]).unwrap())
}

/// Four columns of three samples: column k holds k*10 + (1, 2, 3).
fn four_columns() -> Value {
    let data: Vec<f64> = (1..=4)
        .flat_map(|k| (1..=3).map(move |r| (k * 10 + r) as f64))
        .collect();
    matrix(3, 4, &data)
}

fn handles(value: &Value) -> Vec<f64> {
    match value {
        Value::HandleObject(_) => vec![super::first_line_handle(value)],
        Value::ObjectArray(a) => {
            assert_eq!(a.shape(), [a.data().len(), 1]);
            a.data().iter().map(super::first_line_handle).collect()
        }
        Value::Num(handle) => vec![*handle],
        Value::Tensor(tensor) => {
            let data = tensor.materialize_f64();
            assert_eq!(tensor.shape(), &[data.len(), 1], "handles are a column");
            data
        }
        other => panic!("expected handles, got {other:?}"),
    }
}

fn first_y(handle: f64, property: &str) -> f64 {
    match get_builtin(vec![Value::Num(handle), Value::String(property.into())]).unwrap() {
        Value::Tensor(tensor) => tensor.materialize_f64()[0],
        Value::Num(value) => value,
        other => panic!("expected numeric {property}, got {other:?}"),
    }
}

fn plot(args: Vec<Value>) -> Value {
    block_on(super::plot_builtin_registered(
        None,
        builtin_arguments(args),
    ))
    .expect("plot")
}

#[test]
fn plot_returns_one_handle_per_line_in_creation_order() {
    let _guard = setup_plot_tests();
    let x = row(&[1.0, 2.0, 3.0]);
    // plot(Y), plot(x, Y), plot(X, Y): one line per column.
    for args in [
        vec![four_columns()],
        vec![x.clone(), four_columns()],
        vec![
            matrix(3, 4, &(0..12).map(|i| (i % 3) as f64).collect::<Vec<_>>()),
            four_columns(),
        ],
    ] {
        let _ = clear_figure(None);
        let h = handles(&plot(args));
        assert_eq!(h.len(), 4);
        for (k, handle) in h.iter().enumerate() {
            assert_eq!(first_y(*handle, "YData"), ((k + 1) * 10 + 1) as f64);
        }
        let fig = clone_figure(current_figure_handle()).unwrap();
        assert_eq!(fig.plots().count(), 4);
    }
    // plot(x1,y1,x2,y2,x3,y3) with line specs: one line per data group.
    let _ = clear_figure(None);
    let h = handles(&plot(vec![
        x.clone(),
        row(&[1.0, 1.0, 1.0]),
        Value::String("r".into()),
        x.clone(),
        row(&[2.0, 2.0, 2.0]),
        x.clone(),
        row(&[3.0, 3.0, 3.0]),
        Value::String("--".into()),
    ]));
    assert_eq!(h.len(), 3);
    for (k, handle) in h.iter().enumerate() {
        assert_eq!(first_y(*handle, "YData"), (k + 1) as f64);
    }
    // A data group with a matrix expands in place: 1 + 4 + 1 lines.
    let _ = clear_figure(None);
    let h = handles(&plot(vec![
        x.clone(),
        row(&[0.0, 0.0, 0.0]),
        x.clone(),
        four_columns(),
        x.clone(),
        row(&[9.0, 9.0, 9.0]),
    ]));
    assert_eq!(h.len(), 6);
    assert_eq!(first_y(h[0], "YData"), 0.0);
    assert_eq!(first_y(h[4], "YData"), 41.0);
    assert_eq!(first_y(h[5], "YData"), 9.0);
    // One line returns a scalar handle.
    let _ = clear_figure(None);
    let line = plot(vec![x, row(&[1.0, 2.0, 3.0])]);
    let Value::HandleObject(ref handle) = line else {
        panic!("expected a line object")
    };
    assert!(handle.class_name.is(runmat_types::standard::GRAPHICS_LINE));
    let found = crate::builtins::plotting::findobj::findobj_builtin(vec![
        Value::from("Type"),
        Value::from("line"),
    ])
    .unwrap();
    assert_eq!(found, line);
    clear_figure(None).unwrap();
    assert!(get_builtin(vec![line, Value::from("YData")]).is_err());
}

#[test]
fn line_family_constructors_return_every_handle() {
    let _guard = setup_plot_tests();
    let x = row(&[1.0, 2.0, 3.0]);
    let count = |value: crate::BuiltinResult<Value>| handles(&value.expect("constructor")).len();
    let _ = clear_figure(None);
    assert_eq!(
        count(block_on(
            crate::builtins::plotting::semilogx::semilogx_builtin(
                None,
                builtin_arguments(vec![x.clone(), four_columns()]),
            )
        )),
        4
    );
    let _ = clear_figure(None);
    assert_eq!(
        count(block_on(
            crate::builtins::plotting::semilogy::semilogy_builtin(
                None,
                builtin_arguments(vec![x.clone(), four_columns()]),
            )
        )),
        4
    );
    let _ = clear_figure(None);
    assert_eq!(
        count(block_on(crate::builtins::plotting::loglog::loglog_builtin(
            None,
            builtin_arguments(vec![
                x.clone(),
                four_columns(),
                x.clone(),
                row(&[1.0, 2.0, 3.0])
            ]),
        ))),
        5
    );
    let _ = clear_figure(None);
    assert_eq!(
        count(block_on(crate::builtins::plotting::line::line_builtin(
            None,
            builtin_arguments(vec![x.clone(), four_columns()]),
        ))),
        4
    );
    let _ = clear_figure(None);
    let h3 = block_on(crate::builtins::plotting::plot3::plot3_builtin(
        None,
        builtin_arguments(vec![
            x.clone(),
            x.clone(),
            row(&[1.0, 1.0, 1.0]),
            x.clone(),
            x.clone(),
            row(&[2.0, 2.0, 2.0]),
        ]),
    ))
    .expect("plot3");
    let h3 = handles(&h3);
    assert_eq!(h3.len(), 2);
    assert_eq!(first_y(h3[1], "ZData"), 2.0);
    // stairs(Y) and stairs(x, Y): one stairstep line per column, colors cycling.
    for args in [vec![four_columns()], vec![x.clone(), four_columns()]] {
        let _ = clear_figure(None);
        let h = handles(
            &block_on(crate::builtins::plotting::stairs::stairs_builtin(
                None,
                builtin_arguments(args),
            ))
            .expect("stairs"),
        );
        assert_eq!(h.len(), 4);
        for (k, handle) in h.iter().enumerate() {
            assert_eq!(first_y(*handle, "YData"), ((k + 1) * 10 + 1) as f64);
        }
        let colors: Vec<Value> = h
            .iter()
            .map(|handle| get_builtin(vec![Value::Num(*handle), Value::String("Color".into())]))
            .collect::<Result<_, _>>()
            .unwrap();
        assert_ne!(colors[0], colors[1]);
    }
}

#[test]
fn legend_subset_lists_entries_in_subset_order() {
    let _guard = setup_plot_tests();
    let h = handles(&plot(vec![row(&[1.0, 2.0, 3.0]), four_columns()]));
    let subset = Value::Tensor(Tensor::new(vec![h[2], h[0]], vec![1, 2]).unwrap());
    let labels = Value::Cell(
        runmat_value::CellArray::new(
            vec![Value::String("third".into()), Value::String("first".into())],
            1,
            2,
        )
        .unwrap(),
    );
    let legend =
        crate::builtins::plotting::legend::legend_builtin(builtin_arguments(vec![subset, labels]))
            .expect("legend");
    let fig = clone_figure(current_figure_handle()).unwrap();
    let entries: Vec<String> = fig
        .legend_entries_for_axes(0)
        .into_iter()
        .map(|entry| entry.label)
        .collect();
    assert_eq!(entries, vec!["third", "first"]);
    // get(lgd, 'String') reads the same per-axes entry list.
    let snapshot =
        crate::builtins::plotting::state::legend_entries_snapshot(current_figure_handle(), 0)
            .unwrap();
    assert_eq!(snapshot[0].label, "third");
    assert!(legend > 0.0);
}

#[test]
fn get_and_set_visit_every_handle_of_an_array() {
    let _guard = setup_plot_tests();
    let h = plot(vec![
        row(&[1.0, 2.0, 3.0]),
        matrix(3, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    ]);
    let ids = handles(&h);
    assert_eq!(ids.len(), 2);
    let axes = crate::builtins::plotting::state::current_axes_state();
    let id = crate::builtins::plotting::state::encode_axes_handle(axes.handle, axes.active_index);
    let Value::ObjectArray(children) = crate::builtins::plotting::findobj::allchild_builtin(
        builtin_arguments(vec![Value::Num(id)]),
    )
    .unwrap() else {
        panic!("expected line and ruler objects")
    };
    for id in &ids {
        let expected =
            crate::builtins::plotting::state::existing_plot_child_graphics_receiver(*id as u64)
                .unwrap();
        assert_eq!(children.data().iter().filter(|v|matches!(v,Value::HandleObject(handle) if crate::object::handle_validity::graphics_handle_lease(handle).is_some_and(|r|r.shares_lease(&expected)))).count(),1);
    }
    crate::builtins::plotting::set::set_builtin(vec![
        h.clone(),
        Value::String("LineWidth".into()),
        Value::Num(3.0),
    ])
    .expect("set on a handle vector");
    for id in &ids {
        assert_eq!(first_y(*id, "LineWidth"), 3.0);
    }
    // get(H, name) on a vector is an n-by-1 cell, one value per handle.
    let widths = get_builtin(vec![h.clone(), Value::String("LineWidth".into())]).unwrap();
    let Value::Cell(cell) = widths else {
        panic!("get on a handle vector returns a cell, got {widths:?}");
    };
    assert_eq!(cell.shape(), &[2, 1]);
    // get(H) on a vector is an n-by-1 struct array.
    let all = get_builtin(vec![h]).unwrap();
    let Value::StructArray(array) = all else {
        panic!("get(H) on a handle vector returns a struct array, got {all:?}");
    };
    assert_eq!(array.shape(), &[2, 1]);
}
