use super::*;
use crate::call::BuiltinArguments;
use crate::context::{
    GraphicsCallbackReceipt, GraphicsFlushDisposition, GraphicsFlushReceipt, GraphicsFlushRequest,
    GraphicsPresentation, RuntimeGraphicsFlushOperation, RuntimeGraphicsPresentationService,
    RuntimeServicePorts,
};
use crate::execution::RuntimeExecutionService;
use runmat_plot::plots::text_markup::TextInterpreter;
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
    staged: Cell<u32>,
    expected_tables: Cell<usize>,
    axes_geometry: Cell<Option<runmat_plot::plots::app_geometry::GridAxesGeometry>>,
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

    fn stage_scene(
        &self,
        receiver: GraphicsReceiverRef,
    ) -> BuiltinResult<crate::context::GraphicsSceneStaging> {
        assert!(graphics_receiver_valid(&receiver));
        self.staged.set(self.staged.get() + 1);
        Ok(crate::context::GraphicsSceneStaging::DeferredToFlush)
    }

    fn presented_grid_axes_geometry(
        &self,
        _: &RuntimeContext,
        figure: &GraphicsReceiverRef,
        _: &runmat_value::GraphicsSceneLease,
        _: usize,
    ) -> BuiltinResult<Option<runmat_plot::plots::app_geometry::GridAxesGeometry>> {
        assert!(graphics_receiver_valid(figure));
        Ok(self.axes_geometry.get())
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    fn prepare_native_child_wait<'a>(
        &'a self,
        runtime: &'a RuntimeContext,
        request: crate::context::ChildWaitRequest,
    ) -> Result<crate::context::NativeFigureWaitCompletion<'a>, RuntimeError> {
        request.check(runtime)?;
        Ok(Box::pin(async move { request.observe(runtime).await }))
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
    let _filesystem_state = crate::builtins::common::test_support::filesystem_state_test_guard();
    let _registry = lock_plot_test_registry();
    runmat_gc::gc_test_context(|| {
        reset_plot_state();
        let host = Rc::new(Host::default());
        host.expected_tables.set(1);
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
            .with_service_ports(
                RuntimeServicePorts::default().with_graphics_presentation(host.clone()),
            )
            .with_search_path(Arc::new(
                crate::builtins::common::path_state::SearchPath::new("/workspace/icons".into()),
            ));
        let _scope = runtime.enter();
        let parent =
            futures::executor::block_on(crate::builtins::plotting::uifigure::uifigure_builtin(
                Some(runtime.clone()),
                BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
            ))
            .unwrap();
        let owner = current_figure_handle();
        let data = Value::Tensor(
            runmat_value::Tensor::new_integer(
                runmat_value::IntegerStorage::U64(vec![u64::MAX, 1, 2, 3]),
                vec![2, 2],
            )
            .unwrap(),
        );
        let create_table = |data: &Value| {
            let arguments = [parent.value().clone(), Value::from("Data"), data.clone()];
            futures::executor::block_on(crate::builtins::table::builtins::uitable_builtin(
                Some(runtime.clone()),
                BuiltinArguments::from_borrowed(&arguments, Some(&runtime)).unwrap(),
            ))
        };

        host.reject_before_commit.set(true);
        assert!(create_table(&data).is_err());
        assert_eq!(host.presentations.get(), 0);
        assert!(clone_figure(owner).unwrap().ui_tables().is_empty());

        host.reject_before_commit.set(false);
        host.reject_presentation.set(true);
        assert!(create_table(&data).is_err());
        assert!(clone_figure(owner).unwrap().ui_tables().is_empty());

        host.reject_presentation.set(false);
        let table = create_table(&data).unwrap();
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

        use crate::builtins::plotting::properties::ui_style;
        use crate::builtins::table::{
            table_height, table_variable_names_from_object, table_variables,
        };
        use runmat_plot::plots::figure::{
            UiTableCellStyle, UiTableFontAngle, UiTableFontWeight, UiTableHorizontalClipping,
            UiTableIcon, UiTableIconAlignment, UiTableTextAlignment,
        };
        use runmat_types::standard::UI_STYLE;
        use runmat_value::{
            CellArray, CharArray, IntegerStorage, ObjectInstance, StringArray, Tensor,
        };
        let construct = |args: &[Value]| {
            ui_style::construct(
                &runtime,
                crate::call::FunctionArgumentView::from_slice(args),
            )
        };
        let apply = |table: &Value, style: &Value, target: Option<(&str, &Value)>| {
            let mut args = vec![table.clone(), style.clone()];
            if let Some((tag, index)) = target {
                args.push(Value::string(tag));
                args.push(index.clone());
            }
            futures::executor::block_on(styles::add_arguments(
                &runtime,
                crate::call::FunctionArgumentView::from_slice(&args),
            ))
        };
        let add_object = |target, style: &Value| {
            futures::executor::block_on(styles::add(&runtime, table.value(), target, style))
        };
        let add = |target, pairs: &[(&str, &Value)]| {
            let style = ui_style::materialize(&runtime, None, pairs)?;
            add_object(target, style.value())
        };
        let remove = |order: Option<Value>| {
            let mut args = vec![table.value().clone()];
            args.extend(order);
            futures::executor::block_on(styles::remove_arguments(
                &runtime,
                crate::call::FunctionArgumentView::from_slice(&args),
            ))
        };
        let painted =
            |row, column| clone_figure(owner).unwrap().ui_tables()[0].cell_style(row, column);
        let red = Value::from("#ff0000");
        let green = Value::from("#00ff00");
        let blue = Value::from("#0000ff");
        let yellow = Value::from("#ffff00");
        let right = Value::from("right");
        let left = Value::from("left");
        let bold = Value::from("bold");
        let italic = Value::from("italic");
        let normal = Value::from("normal");
        let monospace = Value::from("Fixture Mono");
        let proportional = Value::from("proportional");
        let success = Value::from("success");
        let no_icon = Value::from("none");
        let missing_named_target = Value::from("Torque");
        assert!(
            add(
                styles::Target::ColumnNames(&missing_named_target),
                &[("BackgroundColor", &red)],
            )
            .is_err(),
            "a matrix Data value does not acquire named columns"
        );
        let empty_style = construct(&[]).unwrap();
        assert!(
            ui_style::style_object(&runtime, empty_style.value(), "test")
                .unwrap()
                .property("FontColor")
                .is_none()
        );
        assert!(construct(&[Value::from("FontColor")]).is_err());
        assert!(construct(&[Value::Bool(true), red.clone()]).is_err());
        let literal = Value::from("none");
        let whole_style = construct(&[
            Value::CharArray(CharArray::new_row("backgroundColor")),
            red.clone(),
            Value::string("FontColor"),
            blue.clone(),
            Value::string("Interpreter"),
            literal.clone(),
        ])
        .unwrap();
        apply(table.value(), whole_style.value(), None).unwrap();
        let successor = ui_style::materialize(
            &runtime,
            Some(whole_style.value()),
            &[("BackgroundColor", &green)],
        )
        .unwrap();
        assert_eq!(
            ui_style::style_object(&runtime, successor.value(), "test")
                .unwrap()
                .property("BackgroundColor"),
            Some(&green),
        );
        // s.Property reads: colors as RGB, unset properties empty.
        let read = |style: &Value, name: &str| {
            let Value::Object(object) = style else {
                panic!("Style object")
            };
            ui_style::read_member(Some(&runtime), object, name)
                .expect("a Style member")
                .unwrap()
        };
        let named = ui_style::materialize(
            &runtime,
            None,
            &[("BackgroundColor", &Value::string("red"))],
        )
        .unwrap();
        assert_eq!(
            read(named.value(), "backgroundcolor"),
            Value::Tensor(runmat_value::Tensor::new_2d(vec![1., 0., 0.], 1, 3).unwrap())
        );
        assert!(matches!(read(named.value(), "FontColor"), Value::Tensor(t) if t.is_empty()));
        assert!(matches!(read(named.value(), "FontWeight"), Value::CharArray(c) if c.cols == 0));
        let Value::Object(object) = named.value() else {
            unreachable!()
        };
        assert!(ui_style::read_member(Some(&runtime), object, "Nope")
            .unwrap()
            .is_err());
        drop(whole_style);
        let cells_style = ui_style::materialize(
            &runtime,
            None,
            &[
                ("BackgroundColor", &green),
                ("HorizontalAlignment", &right),
                ("FontWeight", &bold),
                ("FontAngle", &italic),
                ("HorizontalClipping", &left),
                ("FontName", &monospace),
                ("Icon", &success),
                ("IconAlignment", &right),
            ],
        )
        .unwrap();
        // [1 1; 2 1], encoded in MATLAB column-major order with exact integers.
        let cells = Value::Tensor(
            Tensor::new_integer(IntegerStorage::I16(vec![1, 2, 1, 1]), vec![2, 2]).unwrap(),
        );
        apply(table.value(), cells_style.value(), Some(("cell", &cells))).unwrap();
        assert_eq!(painted(0, 0).font_weight, Some(UiTableFontWeight::Bold));
        assert_eq!(painted(0, 0).font_angle, Some(UiTableFontAngle::Italic));
        assert_eq!(painted(1, 0).font_weight, Some(UiTableFontWeight::Bold));
        assert_eq!(painted(0, 1).font_weight, None);
        let rows_style = ui_style::materialize(
            &runtime,
            None,
            &[
                ("BackgroundColor", &yellow),
                ("FontWeight", &normal),
                ("FontAngle", &normal),
                ("HorizontalClipping", &right),
                ("FontName", &proportional),
                ("Icon", &no_icon),
            ],
        )
        .unwrap();
        let rows = Value::Tensor(Tensor::from_f32(vec![1.0, 2.0], vec![2, 1]).unwrap());
        apply(table.value(), rows_style.value(), Some(("row", &rows))).unwrap();
        let ordered = styles::read(&runtime, table.value()).unwrap();
        assert_eq!(ordered.len(), 3, "the row vector is one style application");
        assert_eq!(ordered[2].targets.len(), 2);
        drop(ordered);
        let configurations = |count| {
            let rooted = styles::configurations(&runtime, table.value()).unwrap();
            let Value::Object(value) = rooted.value() else {
                panic!("expected a table of applied Styles");
            };
            assert_eq!(table_height(value).unwrap(), count);
            assert_eq!(
                table_variable_names_from_object(value).unwrap(),
                ["Target", "TargetIndex", "Style"],
            );
            rooted
        };
        let applied = configurations(3);
        let Value::Object(configurations_table) = applied.value() else {
            unreachable!();
        };
        let variables = table_variables(configurations_table).unwrap();
        // R2026a: Target is categorical and rows are named by application order.
        assert!(matches!(
            variables.fields.get("Target"),
            Some(Value::Object(target)) if target.is_class(runmat_types::standard::CATEGORICAL)
        ));
        assert_eq!(
            crate::builtins::table::selected_row_names(configurations_table, &[0, 1, 2]).unwrap(),
            Some(vec!["1".to_owned(), "2".to_owned(), "3".to_owned()])
        );
        let Some(Value::ObjectArray(objects)) = variables.fields.get("Style") else {
            panic!("expected the Style column to use typed object storage");
        };
        assert_eq!(objects.shape(), [3, 1]);
        let stored = ui_style::style_object(&runtime, &objects.data()[0], "test").unwrap();
        assert_eq!(stored.property("BackgroundColor"), Some(&red));
        assert_eq!(stored.property("Interpreter"), Some(&literal));
        let cell_style = ui_style::style_object(&runtime, &objects.data()[1], "test").unwrap();
        assert_eq!(cell_style.property("FontName"), Some(&monospace));
        let Some(Value::Cell(indices)) = variables.fields.get("TargetIndex") else {
            panic!("expected a TargetIndex cell column");
        };
        assert_eq!(
            indices.data()[2],
            Value::Tensor(runmat_value::Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap())
        );
        assert_eq!(
            painted(0, 0),
            UiTableCellStyle {
                background: Some([1.0, 1.0, 0.0]),
                foreground: Some([0.0, 0.0, 1.0]),
                alignment: Some(UiTableTextAlignment::Right),
                font_weight: Some(UiTableFontWeight::Normal),
                font_angle: Some(UiTableFontAngle::Normal),
                horizontal_clipping: Some(UiTableHorizontalClipping::Right),
                font_name: Some("proportional".into()),
                icon: Some(UiTableIcon::Hidden),
                icon_alignment: Some(UiTableIconAlignment::Right),
                interpreter: Some(TextInterpreter::None),
            },
            "later rows override an earlier cell only for properties they specify",
        );
        assert_eq!(painted(1, 1).background, Some([1.0, 1.0, 0.0]));
        assert!(add(styles::Target::Columns(&[3]), &[("FontColor", &red)]).is_err());
        let admitted = host.admissions.get();
        for (target, index) in [
            ("row", Value::Num(1.0 + f64::EPSILON)),
            ("row", cells),
            ("cell", rows),
            (
                "column",
                Value::Int(runmat_value::IntValue::U64((1 << 53) + 1)),
            ),
            ("table", Value::Bool(false)),
        ] {
            assert!(apply(table.value(), empty_style.value(), Some((target, &index))).is_err());
        }
        drop(empty_style);
        assert!(add(
            styles::Target::Table,
            &[("Icon", &Value::from("custom.svg"))]
        )
        .is_err());
        for invalid_icon in [
            Value::Tensor(Tensor::new(vec![f64::NAN], vec![1, 1]).unwrap()),
            Value::Tensor(Tensor::new(vec![1.01], vec![1, 1]).unwrap()),
            Value::Tensor(Tensor::new(vec![0.0; 4], vec![1, 1, 4]).unwrap()),
            Value::Tensor(
                Tensor::new_integer(IntegerStorage::I16(vec![0; 3]), vec![1, 1, 3]).unwrap(),
            ),
        ] {
            assert!(add(styles::Target::Table, &[("Icon", &invalid_icon)]).is_err());
        }
        assert_eq!(host.admissions.get(), admitted);
        assert!(add(
            styles::Target::Table,
            &[("FontAngle", &Value::from("oblique"))]
        )
        .is_err());
        for invalid_order in [
            Value::Tensor(Tensor::new(vec![1.0, 4.0], vec![1, 2]).unwrap()),
            Value::Tensor(Tensor::new(vec![1.0, 0.0], vec![1, 2]).unwrap()),
            Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0, 1.0], vec![2, 2]).unwrap()),
            Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap()),
            Value::Num(1.5),
            Value::Bool(true),
        ] {
            assert!(remove(Some(invalid_order)).is_err());
        }
        assert_eq!(host.admissions.get(), admitted);
        assert_eq!(configurations(3).value(), applied.value());
        assert!(add(
            styles::Target::Table,
            &[("HorizontalClipping", &Value::Bool(false))]
        )
        .is_err());
        let other = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        assert!(styles::read(&other, table.value()).is_err());
        let foreign = ui_style::materialize(&other, None, &[]).unwrap();
        assert!(add_object(styles::Target::Table, foreign.value()).is_err());
        let forged = Value::Object(ObjectInstance::new(UI_STYLE));
        assert!(add_object(styles::Target::Table, &forged).is_err());
        let two_orders = Value::Tensor(
            Tensor::new_integer(IntegerStorage::I16(vec![3, 1]), vec![2, 1]).unwrap(),
        );
        host.reject_before_commit.set(true);
        assert!(remove(Some(two_orders.clone())).is_err());
        assert_eq!(configurations(3).value(), applied.value());
        host.reject_before_commit.set(false);
        remove(Some(two_orders)).unwrap();
        assert_eq!(styles::read(&runtime, table.value()).unwrap().len(), 1);
        let surviving = configurations(1);
        let Value::Object(surviving) = surviving.value() else {
            unreachable!();
        };
        let surviving = table_variables(surviving).unwrap();
        let Some(Value::Cell(surviving_indices)) = surviving.fields.get("TargetIndex") else {
            panic!("expected a TargetIndex cell column");
        };
        assert_eq!(surviving_indices.data(), &indices.data()[1..2]);
        let Some(Value::ObjectArray(surviving_styles)) = surviving.fields.get("Style") else {
            panic!("expected the Style column to use typed object storage");
        };
        assert_eq!(surviving_styles.data(), &objects.data()[1..2]);
        assert_eq!(
            painted(0, 0),
            UiTableCellStyle {
                background: Some([0.0, 1.0, 0.0]),
                foreground: None,
                alignment: Some(UiTableTextAlignment::Right),
                font_weight: Some(UiTableFontWeight::Bold),
                font_angle: Some(UiTableFontAngle::Italic),
                horizontal_clipping: Some(UiTableHorizontalClipping::Left),
                font_name: Some("Fixture Mono".into()),
                icon: Some(UiTableIcon::Success),
                icon_alignment: Some(UiTableIconAlignment::Right),
                interpreter: None,
            },
        );
        assert_eq!(painted(1, 1), UiTableCellStyle::default());
        remove(Some(Value::Num(1.0))).unwrap();
        assert!(styles::read(&runtime, table.value()).unwrap().is_empty());
        configurations(0);
        assert_eq!(painted(0, 0), UiTableCellStyle::default());
        let admitted = host.admissions.get();
        remove(None).unwrap();
        assert_eq!(host.admissions.get(), admitted);
        let staged = host.staged.get();
        host.reject_presentation.set(true);
        let style = construct(&[Value::from("BackgroundColor"), red.clone()]).unwrap();
        assert!(apply(
            table.value(),
            style.value(),
            Some(("table", &Value::from("")))
        )
        .is_err());
        assert_eq!(styles::read(&runtime, table.value()).unwrap().len(), 1);
        assert_eq!(painted(0, 0).background, Some([1.0, 0.0, 0.0]));
        assert_eq!(
            host.staged.get(),
            staged + 1,
            "a committed style retains its ordered state and stages corrective repaint"
        );
        host.reject_presentation.set(false);
        remove(None).unwrap();
        assert_eq!(host.presentations.get(), 9);
        // Interpreter in cells renders markup as uilabel does; the last
        // style that sets it wins and 'none' is an explicit override.
        add(
            styles::Target::Table,
            &[("Interpreter", &Value::from("tex"))],
        )
        .unwrap();
        add(
            styles::Target::Rows(&[2]),
            &[("Interpreter", &Value::from("html"))],
        )
        .unwrap();
        add(
            styles::Target::Cells(&[[1, 1]]),
            &[("Interpreter", &Value::from("latex"))],
        )
        .unwrap();
        assert_eq!(painted(0, 0).interpreter, Some(TextInterpreter::Latex));
        assert_eq!(painted(1, 0).interpreter, Some(TextInterpreter::Html));
        assert_eq!(painted(0, 1).interpreter, Some(TextInterpreter::Tex));
        add(
            styles::Target::Cells(&[[1, 2]]),
            &[("Interpreter", &Value::from("none"))],
        )
        .unwrap();
        assert_eq!(painted(0, 1).interpreter, Some(TextInterpreter::None));
        remove(None).unwrap();
        assert_eq!(painted(0, 0).interpreter, None);
        assert_eq!(host.presentations.get(), 14);

        let grayscale = Value::Tensor(
            Tensor::new_integer(IntegerStorage::I16(vec![i16::MIN, 0, i16::MAX]), vec![1, 3])
                .unwrap(),
        );
        let rgb = Value::Tensor(
            Tensor::new_integer(
                IntegerStorage::U8(vec![
                    255, 0, 128, 0, 0, 255, // red plane
                    0, 255, 0, 0, 128, 255, // green plane
                    0, 0, 255, 32, 64, 255, // blue plane
                ]),
                vec![2, 3, 3, 1],
            )
            .unwrap(),
        );
        host.reject_before_commit.set(true);
        assert!(add(styles::Target::Table, &[("Icon", &grayscale)]).is_err());
        assert_eq!(painted(0, 0).icon, None);
        configurations(0);
        host.reject_before_commit.set(false);
        add(styles::Target::Table, &[("Icon", &grayscale)]).unwrap();
        add(styles::Target::Cells(&[[1, 1]]), &[("Icon", &rgb)]).unwrap();
        let Some(UiTableIcon::Raster(gray_pixels)) = painted(1, 1).icon else {
            panic!("expected a selected grayscale texture source");
        };
        assert_eq!(gray_pixels.size(), [3, 1]);
        assert_eq!(
            gray_pixels.rgba8(),
            &[0, 0, 0, 255, 128, 128, 128, 255, 255, 255, 255, 255]
        );
        let Some(UiTableIcon::Raster(color_pixels)) = painted(0, 0).icon else {
            panic!("expected a selected RGB texture source");
        };
        assert_eq!(color_pixels.size(), [3, 2]);
        assert_eq!(
            color_pixels.rgba8(),
            &[
                255, 0, 0, 255, 128, 0, 255, 255, 0, 128, 64, 255, 0, 255, 0, 255, 0, 0, 32, 255,
                255, 255, 255, 255,
            ]
        );
        let icons = configurations(2);
        let Value::Object(icons_table) = icons.value() else {
            unreachable!();
        };
        let variables = table_variables(icons_table).unwrap();
        let Some(Value::ObjectArray(objects)) = variables.fields.get("Style") else {
            panic!("expected retained typed Styles");
        };
        for (stored, expected) in objects.data().iter().zip([&grayscale, &rgb]) {
            let object = ui_style::style_object(&runtime, stored, "test").unwrap();
            assert_eq!(object.property("Icon"), Some(expected));
        }
        let foreign = ui_style::materialize(&other, None, &[("Icon", &rgb)]).unwrap();
        let admissions = host.admissions.get();
        assert!(add_object(styles::Target::Table, foreign.value()).is_err());
        assert_eq!(host.admissions.get(), admissions);
        remove(None).unwrap();
        assert_eq!(painted(0, 0).icon, None);
        assert_eq!(host.presentations.get(), 17);

        {
            use image::{codecs::png::PngEncoder, ColorType, ImageEncoder};
            use runmat_filesystem::{FsProvider, MemoryFsProvider};
            use std::path::Path;

            let files = Arc::new(MemoryFsProvider::with_current_dir("/workspace"));
            let _file_selection = runmat_filesystem::replace_provider(files.clone());
            let put = |path: &str, bytes: &[u8]| {
                futures::executor::block_on(files.write(Path::new(path), bytes)).unwrap();
            };
            futures::executor::block_on(files.create_dir_all(Path::new("/workspace/icons")))
                .unwrap();
            runmat_filesystem::set_current_dir("/workspace").unwrap();
            let mut png = Vec::new();
            let expected = [11, 12, 13, 255, 231, 239, 241, 128];
            PngEncoder::new(&mut png)
                .write_image(&expected, 2, 1, ColorType::Rgba8)
                .unwrap();
            put("/workspace/icons/palette.PNG", &png);
            put("/workspace/icons/wrong.jpg", &png);
            put("/workspace/icons/huge.png", &vec![0; 8 * 1024 * 1024 + 1]);
            put("/workspace/icons/image.svg", b"<svg");
            let mut too_wide = Vec::new();
            PngEncoder::new(&mut too_wide)
                .write_image(&[0; 129 * 4], 129, 1, ColorType::Rgba8)
                .unwrap();
            put("/workspace/icons/too-wide.png", &too_wide);

            let authored_file = Value::from("palette.PNG");
            add(styles::Target::Table, &[("Icon", &authored_file)]).unwrap();
            let Some(UiTableIcon::Raster(pixels)) = painted(0, 1).icon else {
                panic!("expected decoded selected workspace icon");
            };
            assert_eq!(pixels.size(), [2, 1]);
            assert_eq!(pixels.rgba8(), expected.as_slice());
            let file_configuration = configurations(1);
            let Value::Object(file_table) = file_configuration.value() else {
                unreachable!();
            };
            let variables = table_variables(file_table).unwrap();
            let Some(Value::ObjectArray(objects)) = variables.fields.get("Style") else {
                panic!("expected typed file Style");
            };
            assert_eq!(
                ui_style::style_object(&runtime, &objects.data()[0], "test")
                    .unwrap()
                    .property("Icon"),
                Some(&authored_file),
            );

            let admitted = host.admissions.get();
            for invalid in [
                "wrong.jpg",
                "huge.png",
                "absent.gif",
                "image.svg",
                "file:///workspace/icons/palette.PNG",
            ] {
                assert!(
                    add(styles::Target::Table, &[("Icon", &Value::from(invalid))]).is_err(),
                    "{invalid}"
                );
            }
            assert_eq!(host.admissions.get(), admitted);
            assert_eq!(painted(0, 1).icon, Some(UiTableIcon::Raster(pixels)));
            let pending_style =
                ui_style::materialize(&runtime, None, &[("Icon", &authored_file)]).unwrap();
            let cancellation = runmat_execution::cancellation::CancellationSource::new();
            let cancelled = runtime
                .clone()
                .with_cancellation_token(cancellation.token());
            cancellation.cancel(runmat_execution::CancellationReason::User);
            assert!(futures::executor::block_on(styles::add(
                &cancelled,
                table.value(),
                styles::Target::Table,
                pending_style.value(),
            ))
            .is_err());
            assert_eq!(host.admissions.get(), admitted);
            add(
                styles::Target::Cells(&[[1, 1]]),
                &[("Icon", &Value::from("/workspace/icons/palette.PNG"))],
            )
            .unwrap();
            remove(None).unwrap();
        }
        let after_styles = host.presentations.get();
        assert_eq!(after_styles, 20);

        let parent_args = [
            parent.value().clone(),
            Value::from("Text"),
            Value::from("Unreturned"),
        ];
        host.reject_presentation.set(true);
        assert!(
            futures::executor::block_on(super::super::app_menu::construct(
                &runtime,
                super::super::app_menu::Role::Item,
                crate::call::FunctionArgumentView::from_slice(&parent_args),
            ))
            .is_err()
        );
        assert!(clone_figure(owner).unwrap().app_menu_bar().is_none());
        let parent_selection =
            crate::builtins::plotting::properties::select_graphics_property(parent.value(), "test")
                .unwrap()
                .unwrap();
        assert!(super::super::app_menu::child_receivers_in_paint_order(
            &runtime,
            &parent_selection
        )
        .unwrap()
        .is_empty());
        host.reject_presentation.set(false);

        let menu = futures::executor::block_on(super::super::app_menu::construct(
            &runtime,
            super::super::app_menu::Role::Context,
            crate::call::FunctionArgumentView::from_slice(std::slice::from_ref(parent.value())),
        ))
        .unwrap();
        let context_menu_args = [Value::from("ContextMenu"), menu.value().clone()];
        let set_context = |target: &Value| {
            futures::executor::block_on(
                crate::builtins::plotting::properties::set_receiver_properties_with_runtime(
                    Some(&runtime),
                    target,
                    crate::call::FunctionArgumentView::from_slice(&context_menu_args),
                    "set",
                ),
            )
        };
        let read_context = |target: &Value| {
            futures::executor::block_on(
                crate::builtins::plotting::properties::get_receiver_properties(
                    target,
                    Some("ContextMenu"),
                    "get",
                ),
            )
        };
        set_context(table.value()).unwrap();
        assert_eq!(
            read_context(table.value()).unwrap(),
            Some(menu.value().clone())
        );
        let after_styles = host.presentations.get();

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
        assert_eq!(host.presentations.get(), after_styles);
        assert_eq!(clone_figure(owner).unwrap().ui_tables().len(), 1);
        host.reject_before_commit.set(false);
        host.expected_tables.set(0);
        assert!(delete(&alias).is_ok());
        assert_eq!(host.presentations.get(), after_styles + 1);
        assert!(clone_figure(owner).unwrap().ui_tables().is_empty());
        assert!(!graphics_receiver_valid(selection.receiver()));
        assert!(read_data(&selection, Some(&runtime), "get").is_err());
        assert!(styles::read(&runtime, &alias).is_err());
        let Value::HandleObject(original) = table.value() else {
            panic!("expected native table handle");
        };
        assert!(!crate::is_handle_valid(original));

        host.expected_tables.set(1);
        use runmat_plot::plots::figure::UiTableStyleTarget;
        let mut names = vec!["Torque".to_owned(), "Mass".to_owned()];
        names.extend((2..UiTablePresentation::MAX_COLUMNS).map(|n| format!("Variable{n}")));
        names.push("BeyondPreview".into());
        let mut columns =
            vec![Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap()); names.len()];
        columns[0] = Value::Tensor(
            Tensor::new_integer(
                runmat_value::IntegerStorage::U64(vec![u64::MAX, 1]),
                vec![2, 1],
            )
            .unwrap(),
        );
        let named_data = crate::builtins::table::table_from_columns(names, columns).unwrap();
        let replacement_table = create_table(&named_data).unwrap();
        let replacement = crate::builtins::plotting::properties::select_graphics_property(
            replacement_table.value(),
            "test",
        )
        .unwrap()
        .unwrap();
        assert_eq!(selection.receiver().kind(), replacement.receiver().kind());
        assert!(!selection.receiver().shares_lease(replacement.receiver()));
        assert!(read_context(&alias).is_err());
        assert!(
            matches!(read_context(replacement_table.value()).unwrap(), Some(Value::ObjectArray(array))
            if array.is_empty() && array.class_name().is(runmat_types::standard::GRAPHICS_PLACEHOLDER))
        );
        assert!(delete(&alias).is_err());
        assert!(graphics_receiver_valid(replacement.receiver()));
        assert_eq!(host.presentations.get(), after_styles + 2);

        let named = |selector: &Value, color: &Value| {
            let style = ui_style::materialize(&runtime, None, &[("BackgroundColor", color)])?;
            apply(
                replacement_table.value(),
                style.value(),
                Some(("column", selector)),
            )
        };
        let cell_vector = |names: &[&str]| {
            Value::Cell(
                CellArray::new(
                    names
                        .iter()
                        .map(|name| Value::CharArray(CharArray::new_row(name)))
                        .collect(),
                    names.len(),
                    1,
                )
                .unwrap(),
            )
        };
        let mixed_names = cell_vector(&["Torque", "NotAVariable"]);
        let cell_matrix = Value::Cell(
            CellArray::new(
                vec![Value::CharArray(CharArray::new_row("Torque")); 4],
                2,
                2,
            )
            .unwrap(),
        );
        let before = host.admissions.get();
        assert!(named(&mixed_names, &green).is_err());
        assert!(named(&cell_matrix, &green).is_err());
        assert!(named(&Value::from("torque"), &green).is_err());
        assert_eq!(
            host.admissions.get(),
            before,
            "invalid names never reach the scene host"
        );

        let torque = Value::from("Torque");
        named(&torque, &red).unwrap();
        assert_eq!(painted(0, 0).background, Some([1.0, 0.0, 0.0]));
        assert_eq!(painted(0, 1).background, None);
        let mass = Value::CharArray(CharArray::new_row("Mass"));
        named(&mass, &red).unwrap();
        let both = cell_vector(&["Mass", "Torque"]);
        named(&both, &red).unwrap();
        let truncation = Value::StringArray(
            StringArray::new(vec!["BeyondPreview".into(), "Mass".into()], vec![2, 1]).unwrap(),
        );
        named(&truncation, &green).unwrap();
        assert_eq!(painted(0, 0).background, Some([1.0, 0.0, 0.0]));
        assert_eq!(painted(0, 1).background, Some([0.0, 1.0, 0.0]));
        let ordered = styles::read(&runtime, replacement_table.value()).unwrap();
        assert_eq!(
            ordered[3].targets.as_ref(),
            [
                UiTableStyleTarget::Column {
                    column: UiTablePresentation::MAX_COLUMNS
                },
                UiTableStyleTarget::Column { column: 1 },
            ]
        );
        let readback = styles::configurations(&runtime, replacement_table.value()).unwrap();
        let Value::Object(readback) = readback.value() else {
            panic!("expected ordered named style configurations");
        };
        let variables = table_variables(readback).unwrap();
        let Some(Value::Cell(indices)) = variables.fields.get("TargetIndex") else {
            panic!("expected preserved TargetIndex input values");
        };
        assert_eq!(indices.data(), [torque, mass, both, truncation]);
        host.reject_before_commit.set(true);
        assert!(named(&Value::from("Mass"), &red).is_err());
        host.reject_before_commit.set(false);
        assert_eq!(
            styles::read(&runtime, replacement_table.value())
                .unwrap()
                .len(),
            4
        );
        assert_eq!(painted(0, 1).background, Some([0.0, 1.0, 0.0]));
        // The successful style commits supersede the captured scene, not
        // the table handle. Get selects the current scene from that handle.
        assert!(graphics_receiver_valid(replacement.receiver()));
        assert!(matches!(
            replacement.ensure_current(),
            Err(FigureError::StalePlotSnapshot)
        ));
        assert!(read_data(&replacement, Some(&runtime), "get").is_err());
        let get_data = || {
            let args = [replacement_table.value().clone(), Value::from("Data")];
            futures::executor::block_on(runtime.scope(
                crate::builtins::plotting::get::get_builtin_async(
                    BuiltinArguments::from_borrowed(&args, Some(&runtime)).unwrap(),
                ),
            ))
        };
        assert_eq!(get_data().unwrap(), named_data);

        clear_figure(Some(owner)).unwrap();
        assert!(!graphics_receiver_valid(replacement.receiver()));
        assert!(get_data().is_err());
        // The same language Table remains the data/receiver owner when the
        // selected Grid assigns its cell. The Figure no longer lists it as
        // a direct child and deleting the Grid retires its Table and Layout.
        use crate::call::FunctionArgumentView;
        use crate::execution::object_array::{Class, ObjectArrayConstruction};
        use crate::object::resolve::{load_member_with_context, store_member_traced_in_context};
        let select = |value: &Value| {
            crate::builtins::plotting::properties::select_graphics_property(value, "test")
                .unwrap()
                .unwrap()
        };
        let member = |value: &Value, key: &str| {
            futures::executor::block_on(load_member_with_context(
                Some(&runtime),
                value.clone(),
                key.into(),
                false,
                None,
            ))
        };
        let assign = |value: &Value, key: &str, next: &Value| {
            futures::executor::block_on(store_member_traced_in_context(
                &runtime,
                value.clone(),
                key.into(),
                next.clone(),
                None,
            ))
        };
        host.expected_tables.set(0);
        let grid = futures::executor::block_on(super::super::app_control::create_grid_layout(
            &runtime,
            FunctionArgumentView::from_slice(std::slice::from_ref(parent.value())),
        ))
        .unwrap();
        let label = futures::executor::block_on(super::super::app_control::create_label(
            &runtime,
            FunctionArgumentView::from_slice(std::slice::from_ref(grid.value())),
        ))
        .unwrap();
        let grid_args = [grid.value().clone(), Value::from("Data"), data.clone()];
        host.expected_tables.set(1);
        let create_grid_table = || {
            futures::executor::block_on(crate::builtins::table::builtins::uitable_builtin(
                Some(runtime.clone()),
                BuiltinArguments::from_borrowed(&grid_args, Some(&runtime)).unwrap(),
            ))
        };
        host.reject_before_commit.set(true);
        assert!(create_grid_table().is_err());
        host.reject_before_commit.set(false);
        assert!(clone_figure(owner).unwrap().ui_tables().is_empty());
        let nested = create_grid_table().unwrap();
        assert_eq!(member(nested.value(), "Data").unwrap().value(), &data);
        assert_eq!(
            member(nested.value(), "Parent").unwrap().value(),
            grid.value()
        );
        let layout = member(nested.value(), "Layout").unwrap();
        assert_eq!(
            member(layout.value(), "Row").unwrap().value(),
            &Value::Num(1.0)
        );
        assert_eq!(
            member(layout.value(), "Column").unwrap().value(),
            &Value::Num(2.0)
        );
        assert!(assign(layout.value(), "Row", &Value::Num(3.0)).is_err());
        let row_span = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap());
        assign(layout.value(), "Row", &row_span).unwrap();
        assign(nested.value(), "Layout", layout.value()).unwrap();
        assert_eq!(member(layout.value(), "Row").unwrap().value(), &row_span);
        assert!(
            member(nested.value(), "Position").is_err(),
            "fixture has no measured viewport"
        );
        assert!(
            matches!(member(grid.value(), "Children").unwrap().value(), Value::ObjectArray(array)
            if array.data() == [nested.value().clone(), label.value().clone()])
        );
        let reordered = {
            let family = runmat_value::BuiltinObjectArrayFamily::GraphicsHandle;
            let class = family
                .common_class([Some(label.value()), Some(nested.value())])
                .unwrap();
            let mut builder = ObjectArrayConstruction::with_capacity(
                Some(&runtime),
                Class::BuiltinFamily(family, class),
                2,
                &[2, 1],
                0,
                false,
            )
            .unwrap();
            builder.push(label.value().clone()).unwrap();
            builder.push(nested.value().clone()).unwrap();
            builder.finish().unwrap()
        };
        assign(grid.value(), "Children", reordered.value()).unwrap();
        assert_eq!(
            member(grid.value(), "Children").unwrap().value(),
            reordered.value()
        );
        assert_eq!(member(layout.value(), "Row").unwrap().value(), &row_span);
        let layout_receiver = select(layout.value()).receiver().clone();
        let table_receiver = select(nested.value()).receiver().clone();

        let axes_args = [
            grid.value().clone(),
            Value::from("Units"),
            Value::from("normalized"),
            Value::from("YLim"),
            Value::Tensor(Tensor::new(vec![-2.0, 3.0], vec![1, 2]).unwrap()),
        ];
        let axes = futures::executor::block_on(crate::builtins::plotting::uiaxes::uiaxes_builtin(
            Some(runtime.clone()),
            BuiltinArguments::from_borrowed(&axes_args, Some(&runtime)).unwrap(),
        ))
        .unwrap();
        let axes_receiver = select(axes.value()).receiver().clone();
        let axes_layout = member(axes.value(), "Layout").unwrap();
        assert_eq!(
            member(axes.value(), "Parent").unwrap().value(),
            grid.value()
        );
        assert_eq!(
            member(axes_layout.value(), "Row").unwrap().value(),
            &Value::Num(2.0)
        );
        assert_eq!(
            member(axes_layout.value(), "Column").unwrap().value(),
            &Value::Num(1.0)
        );
        assign(axes_layout.value(), "Column", &Value::Num(2.0)).unwrap();
        assert_eq!(
            member(axes_layout.value(), "Column").unwrap().value(),
            &Value::Num(2.0)
        );
        assign(grid.value(), "BackgroundColor", &Value::from("red")).unwrap();
        assert!(
            member(axes.value(), "OuterPosition").is_err(),
            "fixture has no measured viewport"
        );
        host.axes_geometry
            .set(Some(runmat_plot::plots::app_geometry::GridAxesGeometry {
                position: [20.0, 40.0, 100.0, 80.0],
                inner_position: [40.0, 60.0, 50.0, 40.0],
                parent_size: [200.0, 400.0],
            }));
        let rect =
            |values: [f64; 4]| Value::Tensor(Tensor::new(values.to_vec(), vec![1, 4]).unwrap());
        assert_eq!(
            member(axes.value(), "Units").unwrap().value(),
            &Value::from("normalized")
        );
        assert_eq!(
            member(axes.value(), "Position").unwrap().value(),
            &rect([0.1, 0.1, 0.5, 0.2])
        );
        assert_eq!(
            member(axes.value(), "InnerPosition").unwrap().value(),
            &rect([0.2, 0.15, 0.25, 0.1])
        );
        assign(axes.value(), "Units", &Value::from("pixels")).unwrap();
        assert_eq!(
            member(axes.value(), "OuterPosition").unwrap().value(),
            &rect([20.0, 40.0, 100.0, 80.0])
        );
        assert!(assign(axes.value(), "Units", &Value::from("characters")).is_err());
        assert!(assign(axes.value(), "Position", &rect([1.0, 2.0, 3.0, 4.0])).is_err());
        assert_eq!(
            member(axes_layout.value(), "Column").unwrap().value(),
            &Value::Num(2.0)
        );
        host.axes_geometry.set(None);
        let axes_layout_receiver = select(axes_layout.value()).receiver().clone();
        let plot_args = [
            axes.value().clone(),
            Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap()),
        ];
        let plot =
            futures::executor::block_on(crate::builtins::plotting::plot::plot_builtin_registered(
                Some(runtime.clone()),
                BuiltinArguments::from_borrowed(&plot_args, Some(&runtime)).unwrap(),
            ))
            .unwrap();
        let plot = crate::builtins::plotting::plot::first_line_handle(&plot);
        let plot_receiver = plot_child_graphics_receiver(plot as u64).unwrap().unwrap();
        let other_grid =
            futures::executor::block_on(super::super::app_control::create_grid_layout(
                &runtime,
                FunctionArgumentView::from_slice(std::slice::from_ref(parent.value())),
            ))
            .unwrap();
        host.reject_before_commit.set(true);
        assert!(assign(axes.value(), "Parent", other_grid.value()).is_err());
        assert_eq!(
            member(axes.value(), "Parent").unwrap().value(),
            grid.value()
        );
        assert!(graphics_receiver_valid(&axes_layout_receiver));
        assert!(graphics_receiver_valid(&plot_receiver));
        host.reject_before_commit.set(false);
        assign(axes.value(), "Parent", other_grid.value()).unwrap();
        assert_eq!(
            member(axes.value(), "Parent").unwrap().value(),
            other_grid.value()
        );
        assert_eq!(
            member(other_grid.value(), "Children").unwrap().value(),
            axes.value()
        );
        assert_eq!(
            member(grid.value(), "Children").unwrap().value(),
            reordered.value()
        );
        assert!(graphics_receiver_valid(&axes_receiver));
        assert!(graphics_receiver_valid(&plot_receiver));
        assert!(!graphics_receiver_valid(&axes_layout_receiver));
        let moved_layout = member(axes.value(), "Layout").unwrap();
        let moved_layout_receiver = select(moved_layout.value()).receiver().clone();
        assert_eq!(
            member(moved_layout.value(), "Row").unwrap().value(),
            &Value::Num(1.0)
        );
        assert_eq!(
            member(moved_layout.value(), "Column").unwrap().value(),
            &Value::Num(1.0)
        );
        assign(axes.value(), "Parent", other_grid.value()).unwrap();
        assert!(graphics_receiver_valid(&moved_layout_receiver));
        host.expected_tables.set(0);
        assert!(
            futures::executor::block_on(super::super::app_control::try_delete(
                Some(&runtime),
                grid.value(),
            ))
            .unwrap()
        );
        assert!(!graphics_receiver_valid(&layout_receiver));
        assert!(!graphics_receiver_valid(&table_receiver));
        assert!(graphics_receiver_valid(&axes_receiver));
        assert!(graphics_receiver_valid(&plot_receiver));
        assert!(
            futures::executor::block_on(super::super::app_control::try_delete(
                Some(&runtime),
                other_grid.value(),
            ))
            .unwrap()
        );
        assert!(!graphics_receiver_valid(&axes_receiver));
        assert!(!graphics_receiver_valid(&moved_layout_receiver));
        assert!(!graphics_receiver_valid(&plot_receiver));
        assert!(clone_figure(owner).unwrap().ui_tables().is_empty());
        close_figure(Some(owner)).unwrap();
    });
}

/// MATLAB sets uitable Data with `set` and dot assignment. The live table
/// replaces its Data and preview in one scene commit and keeps its Position
/// and applied styles; a pending `waitfor(t, 'Data')` ends on the change.
#[test]
fn selected_table_data_set_replaces_data_and_preview_and_ends_data_waits() {
    let _files_guard = runmat_filesystem::provider_override_lock();
    let _registry = lock_plot_test_registry();
    runmat_gc::gc_test_context(|| {
        reset_plot_state();
        let _clean_exit = crate::builtins::plotting::state::ResetPlotStateOnDrop;
        let host = Rc::new(Host::default());
        host.expected_tables.set(1);
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
            .with_service_ports(
                RuntimeServicePorts::default().with_graphics_presentation(host.clone()),
            );
        let _scope = runtime.enter();
        let parent =
            futures::executor::block_on(crate::builtins::plotting::uifigure::uifigure_builtin(
                Some(runtime.clone()),
                BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
            ))
            .unwrap();
        let owner = current_figure_handle();
        // The test host checks that the first preview cell is u64::MAX.
        let column = |values: Vec<u64>| {
            let rows = values.len();
            Value::Tensor(
                runmat_value::Tensor::new_integer(
                    runmat_value::IntegerStorage::U64(values),
                    vec![rows, 1],
                )
                .unwrap(),
            )
        };
        let first = column(vec![u64::MAX, 1]);
        let arguments = [
            parent.value().clone(),
            Value::from("Data"),
            first.clone(),
            Value::from("Position"),
            Value::Tensor(
                runmat_value::Tensor::new(vec![10.0, 20.0, 300.0, 120.0], vec![1, 4]).unwrap(),
            ),
        ];
        let table = futures::executor::block_on(crate::builtins::table::builtins::uitable_builtin(
            Some(runtime.clone()),
            BuiltinArguments::from_borrowed(&arguments, Some(&runtime)).unwrap(),
        ))
        .unwrap();
        // Each scene commit advances the selection, so read through a fresh one.
        let read = || {
            let selection = crate::builtins::plotting::properties::select_graphics_property(
                table.value(),
                "test",
            )
            .unwrap()
            .unwrap();
            read_data(&selection, Some(&runtime), "get").unwrap()
        };
        let style = crate::builtins::plotting::properties::ui_style::materialize(
            &runtime,
            None,
            &[("BackgroundColor", &Value::from("#ff0000"))],
        )
        .unwrap();
        futures::executor::block_on(styles::add(
            &runtime,
            table.value(),
            styles::Target::Cells(&[[1, 1]]),
            style.value(),
        ))
        .unwrap();
        let set = |pairs: &[Value]| {
            futures::executor::block_on(
                crate::builtins::plotting::properties::set_receiver_properties_with_runtime(
                    Some(&runtime),
                    table.value(),
                    crate::call::FunctionArgumentView::from_slice(pairs),
                    "set",
                ),
            )
        };

        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        type Wait<'a> = std::pin::Pin<
            Box<dyn Future<Output = BuiltinResult<crate::context::FigureWaitOutcome>> + 'a>,
        >;
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        let poll = |wait: &mut Wait<'_>| {
            let waker = futures::task::noop_waker();
            wait.as_mut().poll(&mut Context::from_waker(&waker))
        };
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        let wait_args = [table.value().clone(), Value::from("Data")];
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        let mut data_changed: Wait<'_> = Box::pin(runtime.wait_for_selected_child_arguments(
            BuiltinArguments::from_borrowed(&wait_args, Some(&runtime)).unwrap(),
        ));
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        assert!(poll(&mut data_changed).is_pending());

        // An unknown name changes nothing.
        assert!(set(&[
            Value::from("Data"),
            column(vec![u64::MAX]),
            Value::from("NoSuch"),
            Value::Num(1.0)
        ])
        .is_err());
        assert_eq!(read(), first);

        let second = column(vec![u64::MAX, 7, 8]);
        set(&[Value::from("data"), second.clone()]).unwrap();
        assert_eq!(read(), second);
        let figure = clone_figure(owner).unwrap();
        let preview = &figure.ui_tables()[0];
        assert_eq!(preview.total_rows(), 3);
        assert_eq!(preview.rows()[2][0], "8");
        assert_eq!(preview.position(), [10.0, 20.0, 300.0, 120.0]);
        assert!(preview.cell_style(0, 0).background.is_some());
        assert!(preview.cell_style(1, 0).background.is_none());
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        assert!(matches!(
            poll(&mut data_changed),
            Poll::Ready(Ok(crate::context::FigureWaitOutcome::PropertySatisfied))
        ));
        // The style stays applied when the new Data has no cell for it.
        set(&[Value::from("Data"), column(vec![u64::MAX])]).unwrap();
        assert_eq!(clone_figure(owner).unwrap().ui_tables()[0].total_rows(), 1);
        assert_eq!(styles::read(&runtime, table.value()).unwrap().len(), 1);
    })
}
