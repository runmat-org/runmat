use super::*;
use crate::builtins::common::test_support::builtin_arguments;
use crate::builtins::plotting::state;
use crate::context::{
    HostInteraction, PropertyInspectorResponse, RuntimeHostService, RuntimeServiceFuture,
    RuntimeServicePorts,
};
use runmat_plot::plots::Figure;
use runmat_value::Tensor;

#[derive(Default)]
struct InspectorHost {
    requests: RefCell<Vec<PropertyInspectorRequest>>,
}

impl RuntimeHostService for InspectorHost {
    fn console(&self, _: crate::console::ConsoleStream, _: crate::console::ConsoleText) {}
    fn warning(&self, _: crate::warning_store::RuntimeWarning) {}
    fn interact(
        &self,
        _: HostInteraction,
    ) -> RuntimeServiceFuture<Result<crate::interaction::InteractionResponse, RuntimeError>> {
        panic!("inspect must not reach the console input service")
    }
    fn request_property_inspector(
        &self,
        request: Rc<PropertyInspectorRequest>,
    ) -> RuntimeServiceFuture<Result<PropertyInspectorResponse, RuntimeError>> {
        let response = match &*request {
            PropertyInspectorRequest::Open { .. } => PropertyInspectorResponse::Shown,
            PropertyInspectorRequest::Close => PropertyInspectorResponse::Closed,
        };
        self.requests.borrow_mut().push((*request).clone());
        Box::pin(async move { Ok(response) })
    }
}

fn runtime(host: &Rc<InspectorHost>) -> RuntimeContext {
    RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_host(host.clone()))
}

fn run(runtime: &RuntimeContext, values: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(runtime.scope(inspect_builtin(
        Some(runtime.clone()),
        builtin_arguments(values),
    )))
}

fn named_figure(name: &str) -> f64 {
    let mut figure = Figure::new();
    figure.set_visible(false);
    let handle = state::import_figure(figure);
    let value = Value::Num(handle.as_u32() as f64);
    futures::executor::block_on(crate::builtins::plotting::set::set_builtin_async(vec![
        value,
        Value::from("Name"),
        Value::from(name),
    ]))
    .expect("name the figure");
    handle.as_u32() as f64
}

fn row<'a>(rows: &'a [PropertyInspectorRow], name: &str) -> &'a PropertyInspectorRow {
    rows.iter()
        .find(|row| row.name == name)
        .unwrap_or_else(|| panic!("{name} row in {rows:?}"))
}

fn last_open(host: &InspectorHost) -> (Vec<String>, Vec<PropertyInspectorRow>) {
    match host.requests.borrow().last().cloned() {
        Some(PropertyInspectorRequest::Open { types, properties }) => (types, properties),
        other => panic!("expected an open request, got {other:?}"),
    }
}

#[test]
fn inspect_opens_edits_groups_and_closes_through_the_selected_host() {
    runmat_gc::gc_test_context(|| {
        let _guard = crate::builtins::plotting::tests::lock_plot_registry();
        state::reset_plot_state();
        let host = Rc::new(InspectorHost::default());
        let runtime = runtime(&host);

        // inspect with no Figure opens an empty inspector.
        run(&runtime, vec![]).unwrap();
        assert_eq!(last_open(&host), (Vec::new(), Vec::new()));

        // inspect with no argument shows the current Figure.
        let first = named_figure("First");
        run(&runtime, vec![]).unwrap();
        let (types, rows) = last_open(&host);
        assert_eq!(types, ["figure"]);
        assert_eq!(row(&rows, "Name").value.as_deref(), Some("First"));
        assert!(row(&rows, "Name").editable);
        assert!(!row(&rows, "Type").editable);
        // A figure's Handle is its identity; the panel shows it read-only.
        assert!(!row(&rows, "Handle").editable);

        // inspect(h): an edit in the panel changes the object.
        run(&runtime, vec![Value::Num(first)]).unwrap();
        let rows = futures::executor::block_on(
            runtime.apply_property_inspector_edit("Name", Value::from("Edited")),
        )
        .unwrap();
        assert_eq!(row(&rows, "Name").value.as_deref(), Some("Edited"));
        let name = crate::builtins::plotting::get::get_builtin(vec![
            Value::Num(first),
            Value::from("Name"),
        ])
        .unwrap();
        assert_eq!(display(&name), "Edited");
        assert_eq!(
            futures::executor::block_on(
                runtime.apply_property_inspector_edit("Type", Value::from("axes")),
            )
            .unwrap_err()
            .identifier(),
            Some("RunMat:inspect:ReadOnly")
        );

        // inspect([h1 h2]): common properties, mixed values, edits to both.
        let second = named_figure("Second");
        let pair = Value::Tensor(Tensor::new(vec![first, second], vec![1, 2]).unwrap());
        run(&runtime, vec![pair]).unwrap();
        let (types, rows) = last_open(&host);
        assert_eq!(types, ["figure", "figure"]);
        assert_eq!(row(&rows, "Name").value, None, "different names are mixed");
        assert_eq!(row(&rows, "Type").value.as_deref(), Some("figure"));
        let rows = futures::executor::block_on(
            runtime.apply_property_inspector_edit("Name", Value::from("Both")),
        )
        .unwrap();
        assert_eq!(row(&rows, "Name").value.as_deref(), Some("Both"));
        for handle in [first, second] {
            let name = crate::builtins::plotting::get::get_builtin(vec![
                Value::Num(handle),
                Value::from("Name"),
            ])
            .unwrap();
            assert_eq!(display(&name), "Both");
        }

        // A closed handle is refused before the host is asked, and a closed
        // inspected object refuses later edits.
        state::close_figure(Some(state::FigureHandle::from(second as u32))).unwrap();
        let before = host.requests.borrow().len();
        assert_eq!(
            run(&runtime, vec![Value::Num(second)])
                .unwrap_err()
                .identifier(),
            Some("RunMat:inspect:InvalidObject")
        );
        assert_eq!(host.requests.borrow().len(), before);
        assert_eq!(
            futures::executor::block_on(
                runtime.apply_property_inspector_edit("Name", Value::from("Late")),
            )
            .unwrap_err()
            .identifier(),
            Some("RunMat:inspect:InvalidObject")
        );

        // inspect -close closes the panel; edits then have no target.
        run(&runtime, vec![Value::from("-close")]).unwrap();
        assert_eq!(
            host.requests.borrow().last(),
            Some(&PropertyInspectorRequest::Close)
        );
        assert_eq!(
            futures::executor::block_on(
                runtime.apply_property_inspector_edit("Name", Value::from("Late")),
            )
            .unwrap_err()
            .identifier(),
            Some("RunMat:inspect:NotOpen")
        );
        assert_eq!(
            run(&runtime, vec![Value::from("-open")])
                .unwrap_err()
                .identifier(),
            Some("RunMat:inspect:InvalidArgument")
        );
    });
}

#[test]
fn inspect_without_a_host_reports_the_missing_inspector() {
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    assert_eq!(
        run(&runtime, vec![Value::from("-close")])
            .unwrap_err()
            .identifier(),
        Some("RunMat:host:PropertyInspectorUnavailable")
    );
}

#[test]
fn display_text_is_short_and_readable() {
    assert_eq!(display(&Value::Num(3.0)), "3");
    assert_eq!(display(&Value::Bool(true)), "on");
    assert_eq!(display(&Value::from("abc")), "abc");
    let row = Value::Tensor(Tensor::new(vec![0.25, 0.5, 1.0], vec![1, 3]).unwrap());
    assert_eq!(display(&row), "[0.25 0.5 1]");
    let big = Value::Tensor(Tensor::new(vec![0.0; 6], vec![2, 3]).unwrap());
    assert_eq!(display(&big), "[2x3 double]");
}

#[test]
fn handle_valued_rows_describe_graphics_objects_and_stay_read_only() {
    runmat_gc::gc_test_context(|| {
        let _guard = crate::builtins::plotting::tests::lock_plot_registry();
        state::reset_plot_state();
        let host = Rc::new(InspectorHost::default());
        let runtime = runtime(&host);

        let figure = named_figure("Plot");
        state::select_figure(state::FigureHandle::from(figure as u32));
        let axes = crate::builtins::plotting::axes::axes_builtin(vec![]).expect("axes");
        run(&runtime, vec![Value::Num(figure)]).unwrap();
        let (_, rows) = last_open(&host);
        // A figure's parent is the graphics root; its axes show as objects,
        // never as the encoded handle number.
        assert_eq!(row(&rows, "Parent").value.as_deref(), Some("1×1 Root"));
        assert_eq!(row(&rows, "CurrentAxes").value.as_deref(), Some("1×1 Axes"));
        let children = row(&rows, "Children").value.clone().unwrap();
        assert!(children.ends_with(" Axes"), "{children}");
        for name in ["Parent", "Children", "CurrentAxes"] {
            assert!(!row(&rows, name).editable, "{name} is read-only");
        }
        assert!(
            rows.iter()
                .filter_map(|row| row.value.as_deref())
                .all(|value| !value.contains(&format!("{}", axes as i64))),
            "no row shows the encoded axes handle: {rows:?}"
        );
        assert_eq!(
            futures::executor::block_on(
                runtime.apply_property_inspector_edit("CurrentAxes", Value::Num(axes)),
            )
            .unwrap_err()
            .identifier(),
            Some("RunMat:inspect:ReadOnly")
        );

        // An axes' Parent is its Figure.
        run(&runtime, vec![Value::Num(axes)]).unwrap();
        let (types, rows) = last_open(&host);
        assert_eq!(types, ["axes"]);
        assert_eq!(row(&rows, "Parent").value.as_deref(), Some("1×1 Figure"));
    });
}

#[test]
fn graphics_object_text_names_the_class() {
    assert_eq!(graphics_class("axes"), "Axes");
    assert_eq!(graphics_class("root"), "Root");
    assert_eq!(graphics_class("uicontrol"), "UIControl");
    assert_eq!(graphics_class("wordcloud"), "Wordcloud");
    assert_eq!(
        object_text(&[0, 0], "GraphicsPlaceholder"),
        "0×0 GraphicsPlaceholder"
    );
    assert_eq!(object_text(&[2, 1], "Graphics"), "2×1 Graphics");
}
