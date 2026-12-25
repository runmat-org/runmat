use super::super::receiver_wait::FigureWaitOutcome;
use super::*;
use crate::call::FunctionArgumentView;
use crate::context::{
    GraphicsCallbackHostEvent, GraphicsCallbackHostFailure, GraphicsCallbackReceipt,
    GraphicsCallbackResult, GraphicsCallbackRolePayload, GraphicsFlushDisposition,
    GraphicsFlushReceipt, GraphicsFlushRequest, GraphicsPresentation, GraphicsSceneStaging,
    ParallelCapability, RuntimeFreshAppFigurePreparation, RuntimeFreshAppFigureReservation,
    RuntimeGraphicsCallbackQueue, RuntimeGraphicsFlushOperation, RuntimeParallelResources,
    RuntimeParallelService, RuntimeServiceFuture, RuntimeServicePorts,
    RuntimeSourceEvaluationService, SessionSourceEvaluation, SourceEvaluationProvenance,
};
use std::{
    cell::{Cell, RefCell},
    future::Future,
    pin::Pin,
    rc::Rc,
    task::{Context, Poll},
};

fn selected(value: &Value) -> GraphicsPropertySelection {
    crate::builtins::plotting::properties::select_graphics_property(value, "test")
        .unwrap()
        .unwrap()
}

#[test]
fn edit_field_candidates_normalize_values_without_committing_user_drafts() {
    use super::edit_field::{EditFieldState, EditFieldValue};
    let edit = |state: &EditFieldState, args: &[Value]| {
        let args = crate::call::BuiltinArguments::from_borrowed(args, None).unwrap();
        state.edited(args.view())
    };
    let limits = |minimum, maximum| {
        Value::Tensor(runmat_value::Tensor::new(vec![minimum, maximum], vec![1, 2]).unwrap())
    };
    let number = EditFieldState::numeric();
    assert_eq!(number.value(), EditFieldValue::Numeric(Some(0.0)));
    assert_eq!(number.display().unwrap(), "          0");
    let number = edit(&number, &[Value::string("Limits"), limits(1.0, 10.0)]).unwrap();
    assert_eq!(number.value(), EditFieldValue::Numeric(Some(1.0)));
    let number = edit(
        &number,
        &[
            Value::string("Value"),
            Value::Num(3.25),
            Value::string("LowerLimitInclusive"),
            Value::Bool(false),
        ],
    )
    .unwrap();
    assert_eq!(number.value(), EditFieldValue::Numeric(Some(3.25)));
    assert_eq!(number.propose_user_commit("3.25").unwrap(), None);
    assert_eq!(
        number.propose_user_commit(" 7.5e0 ").unwrap(),
        Some(EditFieldValue::Numeric(Some(7.5))),
    );
    for bad in ["1", "11", "NaN", "Inf", "2+3", "4i", "", "2\n3"] {
        assert!(number.propose_user_commit(bad).is_err(), "accepted {bad:?}");
    }
    assert_eq!(number.value(), EditFieldValue::Numeric(Some(3.25)));
    assert!(edit(&number, &[Value::string("Value"), Value::Num(11.0)]).is_err());
    let formatted = edit(
        &number,
        &[
            Value::string("Value"),
            Value::Num(5.5556),
            Value::string("ValueDisplayFormat"),
            Value::string("%.2f Volts (100%%)"),
        ],
    )
    .unwrap();
    assert_eq!(formatted.display().unwrap(), "5.56 Volts (100%)");
    assert_eq!(formatted.presenter_buffer().0, "5.5556");
    assert_eq!(formatted.value(), EditFieldValue::Numeric(Some(5.5556)));
    for malformed in [
        "Volts",
        "%*f",
        "%f%g",
        "%4096.0fV",
        "%99999999999999999999999999999999999999999999999999999f",
        "%f\\n",
    ] {
        assert!(
            edit(
                &formatted,
                &[
                    Value::string("ValueDisplayFormat"),
                    Value::string(malformed)
                ]
            )
            .is_err(),
            "accepted {malformed}"
        );
    }
    let rounded = edit(
        &formatted,
        &[
            Value::string("Limits"),
            limits(1.0, 8.75),
            Value::string("RoundFractionalValues"),
            Value::Bool(true),
        ],
    )
    .unwrap();
    assert_eq!(rounded.value(), EditFieldValue::Numeric(Some(6.0)));
    assert_eq!(rounded.propose_user_commit("6.2").unwrap(), None);
    assert_eq!(
        rounded.propose_user_commit("8.65").unwrap(),
        Some(EditFieldValue::Numeric(Some(8.0)))
    );
    assert_eq!(
        rounded.propose_user_commit("1.25").unwrap(),
        Some(EditFieldValue::Numeric(Some(2.0)))
    );
    assert!(rounded.propose_user_commit("9").is_err());
    assert!(rounded.propose_user_commit("8.9").is_err());
    assert!(edit(&rounded, &[Value::string("Limits"), limits(2.1, 2.9)]).is_err());
    assert_eq!(rounded.value(), EditFieldValue::Numeric(Some(6.0)));
    assert!(edit(
        &number,
        &[
            Value::string("Limits"),
            limits(1.0, 1.0_f64.next_up()),
            Value::string("UpperLimitInclusive"),
            Value::Bool(false)
        ],
    )
    .is_err());
    let empty = edit(
        &number,
        &[
            Value::string("Value"),
            Value::Tensor(runmat_value::Tensor::new(Vec::new(), vec![0, 0]).unwrap()),
            Value::string("AllowEmpty"),
            Value::Bool(true),
            Value::string("Placeholder"),
            Value::string("Enter a number"),
        ],
    )
    .unwrap();
    assert_eq!(empty.value(), EditFieldValue::Numeric(None));
    // The face stays empty; hosts paint the Placeholder from the frame.
    assert_eq!(empty.display().unwrap(), "");
    assert_eq!(empty.placeholder(), "Enter a number");
    assert_eq!(empty.propose_user_commit("").unwrap(), None);
    assert_eq!(
        empty.propose_user_commit("2").unwrap(),
        Some(EditFieldValue::Numeric(Some(2.0))),
    );
    assert_eq!(
        edit(&number, &[Value::string("AllowEmpty"), Value::Bool(true)],)
            .unwrap()
            .propose_user_commit("")
            .unwrap(),
        Some(EditFieldValue::Numeric(None)),
    );

    let text = EditFieldState::text();
    assert_eq!(text.value(), EditFieldValue::Text(String::new()));
    let text = edit(
        &text,
        &[
            Value::string("Value"),
            Value::CharArray(runmat_value::CharArray::new_row("Hello")),
            Value::string("CharacterLimits"),
            limits(0.0, 5.0),
        ],
    )
    .unwrap();
    assert_eq!(text.value(), EditFieldValue::Text("Hello".to_owned()));
    let text = edit(
        &text,
        &[Value::string("CharacterLimits"), limits(6.0, f64::INFINITY)],
    )
    .unwrap();
    assert_eq!(text.value(), EditFieldValue::Text(String::new()));
    assert!(text.propose_user_commit("Hello").is_err());
    assert_eq!(
        text.propose_user_commit("Olá RunMat").unwrap(),
        Some(EditFieldValue::Text("Olá RunMat".to_owned())),
    );
    assert!(text.propose_user_commit("a\nbcded").is_err());
    assert!(text
        .propose_user_commit(
            &"a".repeat(runmat_plot::plots::app_control::MAX_APP_CONTROL_TEXT_BYTES + 1)
        )
        .is_err());
    assert!(edit(&text, &[Value::string("Value"), Value::Num(3.0)]).is_err());
    assert_eq!(text.value(), EditFieldValue::Text(String::new()));
    for (mode, accepted, rejected) in [
        ("letters", "RunMaté", "RunMat1"),
        ("digits", "012٣٤٥", "012٣٤²"),
        ("alphanumerics", "RunMat٣", "RunMat!"),
    ] {
        let field = edit(&text, &[Value::string("InputType"), Value::string(mode)]).unwrap();
        assert_eq!(
            field.propose_user_commit(accepted).unwrap(),
            Some(EditFieldValue::Text(accepted.to_owned()))
        );
        assert!(field.propose_user_commit(rejected).is_err());
        assert!(edit(&field, &[Value::string("Value"), Value::string(rejected)]).is_err());
    }
}

#[test]
fn selected_edit_fields_commit_only_focused_input_on_the_original_scene() {
    use futures::executor::block_on;
    use futures::FutureExt as _;
    use runmat_plot::plots::app_geometry::{AppFrameGeometry, AppGeometrySurface};
    use runmat_value::{GraphicsAppEditorCommit, GraphicsAppEditorOutcome};

    let _registry = lock_plot_test_registry();
    runmat_gc::gc_test_context(|| {
        reset_plot_state();
        let surface = AppGeometrySurface::default();
        let host = Rc::new(Host {
            editor_surface: Some(surface.clone()),
            ..Host::default()
        });
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let pending = std::num::NonZeroUsize::new(8).unwrap();
        // The fixture retains controls across several Figures to test their
        // independent lifetimes. Registration-capacity checks have their own fixture.
        let registrations = std::num::NonZeroUsize::new(32).unwrap();
        let queue =
            RuntimeGraphicsCallbackQueue::new_for_selected(&runtime, pending, registrations);
        let classic_commands = Rc::new(Cell::new(0));
        let runtime = runtime.with_service_ports(
            RuntimeServicePorts::default()
                .with_graphics_presentation(host.clone())
                .with_graphics_callback_queue(queue.downgrade())
                .with_source_evaluation(Rc::new(EvaluateCallback {
                    calls: classic_commands.clone(),
                    close: Rc::new(RefCell::new(None)),
                })),
        );
        let owner = runtime.local_identity();
        let binding = crate::user_functions::test_support::exact_local_binding(&runtime, 7341);
        let callback = crate::user_functions::test_support::exact_local_value(
            "editFieldValueChanged",
            binding.clone(),
        );
        let draft_binding =
            crate::user_functions::test_support::exact_local_binding(&runtime, 7342);
        let changing = crate::user_functions::test_support::exact_local_value(
            "editFieldValueChanging",
            draft_binding.clone(),
        );
        let calls = Rc::new(RefCell::new(Vec::new()));
        let drafts = Rc::new(RefCell::new(Vec::new()));
        let order = Rc::new(RefCell::new(Vec::new()));
        let preview: Rc<RefCell<Option<Value>>> = Rc::new(RefCell::new(None));
        runtime.set_bound_function_invoker(Some(Rc::new({
            let calls = calls.clone();
            let drafts = drafts.clone();
            let order = order.clone();
            let preview = preview.clone();
            move |runtime, actual, args, outputs, _| {
                assert_eq!(runtime.local_identity(), owner);
                let (class, name) = if actual == draft_binding {
                    ("matlab.ui.eventdata.ValueChangingData", "ValueChanging")
                } else {
                    assert_eq!(actual, binding);
                    ("matlab.ui.eventdata.ValueChangedData", "ValueChanged")
                };
                assert_eq!(outputs, 0);
                assert_eq!(args.len(), 2);
                let source = args.get(0).unwrap();
                let Some(Value::Object(event)) = args.get(1) else {
                    panic!("expected the selected control's editor event data");
                };
                assert_eq!(event.class_name().display_name(), class);
                assert_eq!(event.property("Source"), Some(source));
                assert_eq!(
                    event.property("EventName"),
                    Some(&Value::CharArray(runmat_value::CharArray::new_row(name)))
                );
                let value = event.property("Value").unwrap().clone();
                let selection = selected(source);
                let current = read(Some(&runtime), &selection, Some("Value"), "test").unwrap();
                order.borrow_mut().push(name);
                let matches_text = |text| value == Value::CharArray(runmat_value::CharArray::new_row(text));
                let redirect = actual == draft_binding && matches_text("redirect");
                let delete = actual == draft_binding && matches_text("delete");
                let preview = if actual == draft_binding && matches_text("n") {
                    preview.borrow().clone()
                } else {
                    None
                };
                if actual == draft_binding {
                    assert!(event.property("PreviousValue").is_none());
                    assert_eq!(event.property_count(), 3);
                    drafts
                        .borrow_mut()
                        .push((selection.receiver().clone(), current, value));
                } else {
                    let previous = event.property("PreviousValue").unwrap().clone();
                    assert_eq!(current, value, "the callback observes the committed state");
                    calls
                        .borrow_mut()
                        .push((selection.receiver().clone(), previous, value));
                }
                let execution = runtime.clone();
                let source = source.clone();
                crate::execution::admit_executable_sequence_with(&runtime, || async move {
                    if redirect {
                        let args = [Value::string("Value"), Value::string("callback chose this")];
                        let args = crate::call::BuiltinArguments::from_borrowed(&args, Some(&execution))?;
                        assert_eq!(
                            crate::builtins::plotting::properties::set_receiver_properties_with_runtime(
                                Some(&execution), &source, args.view(), "set",
                            ).await?,
                            Some(())
                        );
                    }
                    if delete {
                        assert!(try_delete(Some(&execution), &source).await?);
                    }
                    if let Some(preview) = preview {
                        let args = [Value::string("Value"), Value::string("preview while typing")];
                        let args = crate::call::BuiltinArguments::from_borrowed(&args, Some(&execution))?;
                        assert_eq!(crate::builtins::plotting::properties::set_receiver_properties_with_runtime(
                            Some(&execution), &preview, args.view(), "set",
                        ).await?, Some(()));
                    }
                    Ok(crate::execution::RootedValueSequence::empty())
                })
            }
        })));
        let _scope = runtime.enter();
        let parent = block_on(crate::builtins::plotting::uifigure::uifigure_builtin(
            Some(runtime.clone()),
            crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
        ))
        .unwrap();
        let construct = |values: &[Value]| {
            let args =
                crate::call::BuiltinArguments::from_borrowed(values, Some(&runtime)).unwrap();
            block_on(create_edit_field(&runtime, args.view()))
        };
        let text = construct(&[
            parent.value().clone(),
            Value::string("Value"),
            Value::string("old"),
            Value::string("ValueChangedFcn"),
            callback.clone(),
            Value::string("ValueChangingFcn"),
            changing.clone(),
        ])
        .unwrap();
        let preview_control = construct(&[parent.value().clone()]).unwrap();
        preview.replace(Some(preview_control.value().clone()));
        let number = construct(&[
            parent.value().clone(),
            Value::string("numeric"),
            Value::string("Limits"),
            Value::Tensor(runmat_value::Tensor::new(vec![0.0, 10.0], vec![1, 2]).unwrap()),
            Value::string("AllowEmpty"),
            Value::Bool(true),
            Value::string("ValueChangedFcn"),
            callback.clone(),
        ])
        .unwrap();
        let assign_result = |control: &Value, name, value| {
            let args = [Value::string(name), value];
            let args = crate::call::BuiltinArguments::from_borrowed(&args, Some(&runtime)).unwrap();
            block_on(
                crate::builtins::plotting::properties::set_receiver_properties_with_runtime(
                    Some(&runtime),
                    control,
                    args.view(),
                    "set",
                ),
            )
        };
        let assign =
            |control: &Value, name, value| assign_result(control, name, value).unwrap().unwrap();
        for control in [text.value(), number.value()] {
            assert_eq!(
                read(
                    Some(&runtime),
                    &selected(control),
                    Some("ValueChangedFcn"),
                    "get",
                )
                .unwrap(),
                callback
            );
        }
        assert_eq!(
            read(
                Some(&runtime),
                &selected(text.value()),
                Some("ValueChangingFcn"),
                "get"
            )
            .unwrap(),
            changing
        );
        assign(text.value(), "ValueChangingFcn", Value::string(""));
        assign(text.value(), "Value", Value::string("programmatic"));
        assert!(
            calls.borrow().is_empty(),
            "programmatic assignment is silent"
        );
        let figure = selected(parent.value()).receiver().clone();
        let read_value =
            |value: &Value| read(Some(&runtime), &selected(value), Some("Value"), "get").unwrap();
        let focus_editor = |value: &Value| {
            let control = selected(value);
            let figure = control.figure_receiver().clone();
            let scene = RuntimeGraphicsScene::capture_visible_figure(&figure).unwrap();
            let GraphicsReceiverKind::AppControl { slot, .. } = control.receiver().kind() else {
                panic!("expected exact app-control receiver");
            };
            let mut geometry = AppFrameGeometry::default();
            let (projected, original_ingress) = scene
                .record_app_editor_region(&mut geometry, slot, [0., 0., 100., 22.])
                .unwrap();
            assert!(projected.shares_lease(control.receiver()));
            assert!(surface.presented(surface.begin(&figure, scene.scene()).unwrap(), geometry));
            let focus = surface.focus_editor(&figure, scene.scene(), &projected);
            (scene, focus, original_ingress)
        };
        let drive_sequence = |value: &Value,
                              edits: &[(&str, Option<GraphicsAppEditorCommit>)],
                              replacement: Option<Value>,
                              before_dispatch: Option<&dyn Fn()>| {
            let (scene, mut focus, original_ingress) = focus_editor(value);
            if let Some(replacement) = replacement {
                assign(value, "ValueChangedFcn", replacement);
                assert!(
                    !original_ingress.is_live(),
                    "an already-published canvas frame does not own the replacement callback"
                );
            }
            let mut outcomes = Vec::new();
            for (draft, reason) in edits {
                let before_redraw = (*draft == "n")
                    .then(|| focus.as_ref().unwrap().draft("prior scene probe").unwrap());
                let event = if let Some(reason) = reason {
                    focus.take().unwrap().commit(draft, *reason)
                } else {
                    focus.as_ref().unwrap().draft(draft)
                }
                .unwrap();
                let ticket = presented_editor_ingress(&event)
                    .expect("the input's original scene and control are still live")
                    .request_app_editor(event, &queue.host_admission_token())
                    .unwrap();
                if let Some(before_dispatch) = before_dispatch {
                    before_dispatch();
                }
                let drive = block_on(queue.process());
                if let Some(before_redraw) = before_redraw {
                    let focus = focus.as_ref().unwrap();
                    assert!(!before_redraw.receipt().is_admissible());
                    assert!(surface.owns_editor_focus(focus));
                    assert!(!focus.scene().shares_lease(before_redraw.receipt().scene()));
                }
                assert!(
                    serde_json::to_vec(scene.figure().app_control_frames()).is_err(),
                    "staged editors are not replayable"
                );
                let disposition = ticket.disposition();
                let outcome = ticket.now_or_never().unwrap_or_else(|| {
                    panic!(
                        "editor input {draft:?} ({reason:?}) did not settle after the drain: \
                         {disposition:?}, {drive:?}"
                    )
                });
                outcomes.push((drive, outcome));
            }
            outcomes
        };
        let request_sequence = |value: &Value,
                                edits: &[(&str, Option<GraphicsAppEditorCommit>)],
                                replacement: Option<Value>| {
            drive_sequence(value, edits, replacement, None)
                .into_iter()
                .map(|(drive, outcome)| {
                    drive.unwrap();
                    outcome.unwrap()
                })
                .collect::<Vec<_>>()
        };
        let request = |value: &Value, draft: &str, reason: Option<GraphicsAppEditorCommit>| {
            request_sequence(value, &[(draft, reason)], None)
                .pop()
                .unwrap()
        };
        use GraphicsAppEditorOutcome::{
            Committed, DraftObserved, DraftUnobserved, Rejected, Unchanged,
        };
        use GraphicsCallbackResult::AppEditor;
        let chars = |text| Value::CharArray(runmat_value::CharArray::new_row(text));
        assert_eq!(
            request(text.value(), "new", None),
            AppEditor(DraftUnobserved)
        );
        assert!(calls.borrow().is_empty(), "drafts are not committed events");
        assert_eq!(read_value(text.value()), chars("programmatic"));
        // R2026a numeric edit fields have ValueChangingFcn too; clear it so
        // the numeric draft below stays unobserved.
        assign(number.value(), "ValueChangingFcn", changing.clone());
        assert_eq!(
            read(
                Some(&runtime),
                &selected(number.value()),
                Some("ValueChangingFcn"),
                "test"
            )
            .unwrap(),
            changing
        );
        assign(number.value(), "ValueChangingFcn", Value::string(""));
        assign(text.value(), "ValueChangingFcn", changing.clone());
        assert_eq!(
            read(
                Some(&runtime),
                &selected(text.value()),
                Some("ValueChangingFcn"),
                "test"
            )
            .unwrap(),
            changing
        );
        assign(text.value(), "Value", chars("beforeTyping"));
        assert!(
            drafts.borrow().is_empty(),
            "setting Value doesn't generate a draft"
        );
        assert_eq!(
            request(number.value(), "5", None),
            AppEditor(DraftUnobserved)
        );
        assert_eq!(read_value(text.value()), chars("beforeTyping"));
        assert!(calls.borrow().is_empty());
        // waitfor.html: the program stays suspended while the session processes
        // input. The user's commit ends waits on the edited field, and the
        // ValueChangingFcn's set ends a wait on another control.
        let mut commit_changes =
            pending_control_wait(&runtime, &[text.value().clone(), Value::string("Value")]);
        let mut commit_equals = pending_control_wait(
            &runtime,
            &[
                text.value().clone(),
                Value::string("Value"),
                Value::string("new 🦀"),
            ],
        );
        let mut callback_set = pending_control_wait(
            &runtime,
            &[preview_control.value().clone(), Value::string("Value")],
        );
        for wait in [&mut commit_changes, &mut commit_equals, &mut callback_set] {
            assert!(
                poll_control_wait(wait).is_pending(),
                "the wait suspends before input"
            );
        }
        let before_paint = host.presented.get();
        assert_eq!(
            request_sequence(
                text.value(),
                &[
                    ("n", None),
                    ("new 🦀", None),
                    ("new 🦀", Some(GraphicsAppEditorCommit::Enter))
                ],
                None,
            ),
            [
                AppEditor(DraftObserved),
                AppEditor(DraftObserved),
                AppEditor(Committed)
            ]
        );
        assert_eq!(
            host.presented.get(),
            before_paint + 2,
            "preview and commit each paint once"
        );
        assert_eq!(
            read_value(preview_control.value()),
            chars("preview while typing")
        );
        for wait in [&mut commit_changes, &mut commit_equals, &mut callback_set] {
            assert!(
                control_wait_satisfied(wait),
                "the input resumes the waiting program"
            );
        }
        drop((commit_changes, commit_equals, callback_set));
        {
            let drafts = drafts.borrow();
            assert_eq!(drafts.len(), 3);
            for ((receiver, current, draft), expected) in
                drafts.iter().zip(["n", "new 🦀", "new 🦀"])
            {
                assert!(receiver.shares_lease(selected(text.value()).receiver()));
                assert_eq!(*current, chars("beforeTyping"));
                assert_eq!(*draft, chars(expected));
            }
        }
        assert_eq!(read_value(text.value()), chars("new 🦀"));
        assert_eq!(
            request(text.value(), "blurred", Some(GraphicsAppEditorCommit::Blur)),
            AppEditor(Committed)
        );
        assert_eq!(read_value(text.value()), chars("blurred"));
        assert_eq!(
            request(
                text.value(),
                "blurred",
                Some(GraphicsAppEditorCommit::Enter)
            ),
            AppEditor(Unchanged)
        );
        assert_eq!(
            order.borrow().as_slice(),
            [
                "ValueChanging",
                "ValueChanging",
                "ValueChanging",
                "ValueChanged",
                "ValueChanging",
                "ValueChanged",
            ]
        );
        assert_eq!(drafts.borrow()[2].1, chars("beforeTyping"));
        assert_eq!(drafts.borrow()[2].2, chars("new 🦀"));
        assert_eq!(drafts.borrow()[3].1, chars("new 🦀"));
        assert_eq!(drafts.borrow()[3].2, chars("blurred"));
        let old_scene = RuntimeGraphicsScene::capture_visible_figure(&figure).unwrap();
        let old_control = selected(number.value()).receiver().clone();
        assert_eq!(
            request(number.value(), "11", Some(GraphicsAppEditorCommit::Blur)),
            AppEditor(Rejected)
        );
        assert_eq!(read_value(number.value()), Value::Num(0.0));
        assert_eq!(
            request(number.value(), "3.5", Some(GraphicsAppEditorCommit::Blur)),
            AppEditor(Committed)
        );
        assert_eq!(read_value(number.value()), Value::Num(3.5));
        assert_eq!(
            request(number.value(), "", Some(GraphicsAppEditorCommit::Enter)),
            AppEditor(Committed)
        );
        let empty = Value::Tensor(runmat_value::Tensor::zeros(vec![0, 0]));
        assert_eq!(read_value(number.value()), empty);
        {
            let calls = calls.borrow();
            assert_eq!(
                calls.len(),
                4,
                "unchanged and rejected edits fire no callback"
            );
            assert!(calls[0].0.shares_lease(selected(text.value()).receiver()));
            assert_eq!(calls[0].1, chars("beforeTyping"));
            assert_eq!(calls[0].2, chars("new 🦀"));
            assert!(calls[1].0.shares_lease(selected(text.value()).receiver()));
            assert_eq!(calls[1].1, chars("new 🦀"));
            assert_eq!(calls[1].2, chars("blurred"));
            assert!(calls[2].0.shares_lease(&old_control));
            assert_eq!(calls[2].1, Value::Num(0.0));
            assert_eq!(calls[2].2, Value::Num(3.5));
            assert!(calls[3].0.shares_lease(&old_control));
            assert_eq!(calls[3].1, Value::Num(3.5));
            assert_eq!(calls[3].2, empty);
        }
        let mut redirect_wait = pending_control_wait(
            &runtime,
            &[
                text.value().clone(),
                Value::string("Value"),
                chars("callback chose this"),
            ],
        );
        assert!(poll_control_wait(&mut redirect_wait).is_pending());
        let mut redirected = drive_sequence(
            text.value(),
            &[("redirect", Some(GraphicsAppEditorCommit::Enter))],
            None,
            None,
        );
        let (drive, outcome) = redirected.pop().unwrap();
        assert_eq!(
            drive.unwrap_err().identifier(),
            Some("RunMat:graphics:EditorCommitSuperseded")
        );
        assert_eq!(outcome, Err(GraphicsCallbackHostFailure::CallbackFailed));
        assert_eq!(read_value(text.value()), chars("callback chose this"));
        assert_eq!(calls.borrow().len(), 4);
        assert!(
            control_wait_satisfied(&mut redirect_wait),
            "a callback's set during the user's commit resumes the wait"
        );
        drop(redirect_wait);

        let retire_changing = || assign(text.value(), "ValueChangingFcn", chars(""));
        let mut retired = drive_sequence(
            text.value(),
            &[("never committed", Some(GraphicsAppEditorCommit::Blur))],
            None,
            Some(&retire_changing),
        );
        let (drive, outcome) = retired.pop().unwrap();
        drive.unwrap();
        assert_eq!(outcome, Err(GraphicsCallbackHostFailure::Retired));
        assert_eq!(read_value(text.value()), chars("callback chose this"));
        assert_eq!(calls.borrow().len(), 4);
        assert_eq!(drafts.borrow().len(), 5);
        assert_eq!(
            request(text.value(), "ignored", None),
            AppEditor(DraftUnobserved)
        );

        assert_eq!(
            request_sequence(
                text.value(),
                &[("cleared", Some(GraphicsAppEditorCommit::Blur))],
                Some(chars("")),
            ),
            [AppEditor(Committed)]
        );
        assert_eq!(read_value(text.value()), chars("cleared"));
        assert_eq!(calls.borrow().len(), 4);
        let GraphicsReceiverKind::AppControl { slot, .. } = old_control.kind() else {
            unreachable!()
        };
        assert!(old_scene
            .record_app_editor_region(&mut AppFrameGeometry::default(), slot, [0., 0., 100., 22.],)
            .is_none());

        let ordinary = Value::Num(
            crate::builtins::plotting::figure::figure_builtin(
                Some(runtime.clone()),
                crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
            )
            .unwrap(),
        );
        let ordinary_receiver = figure_graphics_receiver(current_figure_handle())
            .unwrap()
            .unwrap();
        for (style, expected_type) in [("text", "uieditfield"), ("numeric", "uinumericeditfield")] {
            let control = construct(&[ordinary.clone(), Value::string(style)]).unwrap();
            let selection = selected(control.value());
            assert!(selection.figure_receiver().shares_lease(&ordinary_receiver));
            assert_eq!(
                read(Some(&runtime), &selection, Some("Type"), "get").unwrap(),
                chars(expected_type)
            );
        }
        let authored = Value::string("old classic");
        let args = [
            ordinary,
            Value::string("Style"),
            Value::string("edit"),
            Value::string("String"),
            authored.clone(),
            Value::string("Callback"),
            chars("42"),
        ];
        let classic = block_on(create_classic_control(
            &runtime,
            FunctionArgumentView::from_slice(&args),
        ))
        .unwrap();
        let classic = classic.value();
        let receiver = selected(classic);
        assert!(receiver.figure_receiver().shares_lease(&ordinary_receiver));
        let get_classic = |name| read(Some(&runtime), &selected(classic), Some(name), "get");
        assert_eq!(get_classic("Type").unwrap(), chars("uicontrol"));
        assert_eq!(get_classic("Style").unwrap(), chars("edit"));
        assert_eq!(get_classic("String").unwrap(), authored);
        assert_eq!(get_classic("Callback").unwrap(), chars("42"));
        // Every uicontrol style keeps Value; an edit control stores a number.
        assert_eq!(get_classic("Value").unwrap(), Value::Num(0.0));
        assert!(assign_result(classic, "ValueChangingFcn", changing.clone()).is_err());
        assert!(assign_result(classic, "Callback", callback.clone()).is_err());
        assert_eq!(get_classic("Max").unwrap(), Value::Num(1.0));
        let assigned = Value::string("programmatic classic");
        assign(classic, "String", assigned.clone());
        assert_eq!(request(classic, "draft", None), AppEditor(DraftUnobserved));
        assert_eq!(get_classic("String").unwrap(), assigned);
        assert_eq!(classic_commands.get(), 0);
        assert_eq!(
            request(
                classic,
                "committed 🦀",
                Some(GraphicsAppEditorCommit::Enter)
            ),
            AppEditor(Committed),
        );
        assert_eq!(get_classic("String").unwrap(), chars("committed 🦀"));
        assert_eq!(classic_commands.get(), 1);
        assign(classic, "Callback", chars(""));
        assert_eq!(
            request(classic, "after clear", Some(GraphicsAppEditorCommit::Blur)),
            AppEditor(Committed),
        );
        assert_eq!(get_classic("String").unwrap(), chars("after clear"));
        assert_eq!(classic_commands.get(), 1);

        // The original handle survives mode changes; the old frame does not.
        let single_line = selected(classic);
        host.editor_multiline.set(true);
        assign(classic, "Max", Value::Num(3.0));
        assert!(single_line.ensure_current().is_err());
        let authored_lines = Value::string("authored\r\nsecond");
        assign(classic, "String", authored_lines.clone());
        assert_eq!(get_classic("String").unwrap(), authored_lines);
        assert_eq!(
            request(classic, "draft\nsecond", None),
            AppEditor(DraftUnobserved)
        );
        assert_eq!(get_classic("String").unwrap(), authored_lines);
        assert_eq!(
            request(
                classic,
                "committed\nsecond",
                Some(GraphicsAppEditorCommit::Blur)
            ),
            AppEditor(Committed),
        );
        let multiline = selected(classic);
        assert!(multiline.receiver().shares_lease(single_line.receiver()));
        assert!(assign_result(classic, "Max", Value::Num(1.0)).is_err());
        assert!(multiline.ensure_current().is_ok());
        assert_eq!(get_classic("Max").unwrap(), Value::Num(3.0));
        assert_eq!(get_classic("String").unwrap(), chars("committed\nsecond"));
        let downgrade = [
            Value::string("Max"),
            Value::Num(1.0),
            Value::string("String"),
            chars("one line"),
        ];
        block_on(set(
            Some(&runtime),
            &multiline,
            FunctionArgumentView::from_slice(&downgrade),
            "set",
        ))
        .unwrap();
        assert!(multiline.ensure_current().is_err());
        assert_eq!(get_classic("String").unwrap(), chars("one line"));
        assert_eq!(get_classic("Max").unwrap(), Value::Num(1.0));
        assert_eq!(classic_commands.get(), 1);

        let previous = current_figure_handle();
        let figures = registry().figures.len();
        let first_frames = host.first_app_frames.get();
        assert!(construct(&[Value::string("unsupported")]).is_err());
        // A numeric field takes ValueChangingFcn (R2026a); an unknown
        // property still refuses construction without leaving a Figure.
        assert!(construct(&[
            Value::string("numeric"),
            Value::string("NotAProperty"),
            changing.clone()
        ])
        .is_err());
        host.refuse.set(true);
        assert!(construct(&[]).is_err());
        host.refuse.set(false);
        assert_eq!(registry().figures.len(), figures);
        assert_eq!(current_figure_handle(), previous);
        for (arguments, expected) in [
            // An empty text field reads '' (0x0), as MATLAB does.
            (
                vec![],
                Value::CharArray(runmat_value::CharArray::literal("")),
            ),
            (vec![Value::string("numeric")], Value::Num(0.0)),
            (
                vec![Value::string("Value"), Value::string("fresh")],
                chars("fresh"),
            ),
        ] {
            let predecessor = current_figure_handle();
            let control = construct(&arguments).unwrap();
            let selection = selected(control.value());
            let figure = selection.figure_handle();
            assert_ne!(
                figure, predecessor,
                "an omitted parent creates a new uifigure"
            );
            assert_eq!(current_figure_handle(), figure);
            assert_eq!(clone_figure(figure).unwrap().kind(), FigureKind::Ui);
            assert_eq!(read_value(control.value()), expected);
        }
        assert_eq!(host.first_app_frames.get(), first_frames + 3);

        let group_args = [parent.value().clone()];
        let group = block_on(create_button_group(
            &runtime,
            FunctionArgumentView::from_slice(&group_args),
        ))
        .unwrap();
        let number = construct(&[
            Value::string("numeric"),
            Value::string("Value"),
            Value::Num(4.0),
            Value::string("Parent"),
            group.value().clone(),
            Value::string("Limits"),
            Value::Tensor(Tensor::new(vec![1.0, 6.0], vec![1, 2]).unwrap()),
        ])
        .unwrap();
        let active = selected(number.value());
        assert_eq!(
            read(Some(&runtime), &active, Some("Parent"), "get").unwrap(),
            *group.value()
        );
        assert_eq!(read_value(number.value()), Value::Num(4.0));
        let update = [
            Value::string("Value"),
            Value::Num(8.0),
            Value::string("Limits"),
            Value::Tensor(Tensor::new(vec![7.0, 9.0], vec![1, 2]).unwrap()),
        ];
        block_on(set(
            Some(&runtime),
            &active,
            FunctionArgumentView::from_slice(&update),
            "set",
        ))
        .unwrap();
        let active = selected(number.value());
        assert_eq!(read_value(number.value()), Value::Num(8.0));
        assert_eq!(
            read(Some(&runtime), &active, Some("Limits"), "get").unwrap(),
            update[3]
        );
        let invalid = [
            Value::string("Value"),
            Value::Num(12.0),
            Value::string("Limits"),
            update[3].clone(),
        ];
        assert!(block_on(set(
            Some(&runtime),
            &active,
            FunctionArgumentView::from_slice(&invalid),
            "set",
        ))
        .is_err());
        assert!(active.ensure_current().is_ok());
        assert_eq!(read_value(number.value()), Value::Num(8.0));
        let callback_count = calls.borrow().len();
        assign(number.value(), "ValueChangedFcn", callback.clone());
        assign(
            number.value(),
            "ValueDisplayFormat",
            Value::string("%.1f V"),
        );
        assign(number.value(), "RoundFractionalValues", Value::Bool(true));
        assert_eq!(calls.borrow().len(), callback_count);
        let active = selected(number.value());
        assert_eq!(
            read(Some(&runtime), &active, Some("ValueDisplayFormat"), "get").unwrap(),
            chars("%.1f V")
        );
        let GraphicsReceiverKind::AppControl { slot, .. } = active.receiver().kind() else {
            unreachable!()
        };
        let paint_text = || {
            let scene =
                RuntimeGraphicsScene::capture_visible_figure(active.figure_receiver()).unwrap();
            scene
                .figure()
                .app_control_frames()
                .iter()
                .find(|frame| frame.slot == slot)
                .unwrap()
                .text
                .clone()
        };
        assert_eq!(paint_text(), "8.0 V");
        assert_eq!(
            request(number.value(), "8.4", Some(GraphicsAppEditorCommit::Enter)),
            AppEditor(Unchanged)
        );
        assert_eq!(
            request(number.value(), "8.6", Some(GraphicsAppEditorCommit::Blur)),
            AppEditor(Committed)
        );
        assert_eq!(read_value(number.value()), Value::Num(9.0));
        assert_eq!(paint_text(), "9.0 V");
        let calls = calls.borrow();
        assert_eq!(calls.len(), callback_count + 1);
        assert_eq!(calls[callback_count].1, Value::Num(8.0));
        assert_eq!(calls[callback_count].2, Value::Num(9.0));
        assert!(construct(&[
            group.value().clone(),
            Value::string("Parent"),
            parent.value().clone()
        ])
        .is_err());

        // An active editor uses the same control after the mode transition,
        // but only its foreground execution can process the reply.
        let cancellation = runmat_execution::CancellationSource::new();
        let foreground_runtime = runtime
            .clone()
            .with_cancellation_token(cancellation.token());
        let flight = RefCell::new(None);
        let mut foreground = Box::pin(queue.drive_execution_with_host_input(
            &foreground_runtime,
            |selected| {
                flight.replace(Some(selected));
                futures::future::pending::<()>()
            },
        ));
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(foreground.as_mut().poll(&mut cx).is_pending());
        let lease = flight.take().expect("the original foreground owns input");
        let submit_active = |value| {
            let (_, focus, _) = focus_editor(classic);
            let event = focus
                .unwrap()
                .commit(value, GraphicsAppEditorCommit::Enter)
                .unwrap();
            presented_editor_ingress(&event)
                .unwrap()
                .request_app_editor_with_execution(
                    event,
                    &queue.host_admission_token(),
                    Some(&lease),
                )
        };
        let committed = submit_active("foreground edit").unwrap();
        assert_eq!(get_classic("String").unwrap(), chars("one line"));
        assert!(foreground.as_mut().poll(&mut cx).is_pending());
        assert_eq!(block_on(committed), Ok(AppEditor(Committed)));
        assert_eq!(get_classic("String").unwrap(), chars("foreground edit"));

        let abandoned = submit_active("never committed").unwrap();
        drop(foreground);
        assert_eq!(
            block_on(abandoned),
            Err(GraphicsCallbackHostFailure::Retired)
        );
        assert!(submit_active("cannot replay the old flight").is_err());
        block_on(queue.process()).unwrap();
        assert_eq!(get_classic("String").unwrap(), chars("foreground edit"));

        // A final-draft callback that deletes its own field completes, as a
        // MATLAB callback keeps running after deleting its source. The Enter
        // commit has no control left to change: it is dropped, the draft is
        // observed and the queue keeps serving events.
        let removed = construct(&[parent.value().clone()]).unwrap();
        let original_removed = selected(removed.value()).receiver().clone();
        assign(removed.value(), "ValueChangingFcn", changing.clone());
        assign(removed.value(), "ValueChangedFcn", callback.clone());
        let commit_count = calls.len();
        let draft_count = drafts.borrow().len();
        let mut deleted = drive_sequence(
            removed.value(),
            &[("delete", Some(GraphicsAppEditorCommit::Enter))],
            None,
            None,
        );
        let (drive, outcome) = deleted.pop().unwrap();
        drive.unwrap();
        assert_eq!(outcome, Ok(AppEditor(DraftObserved)));
        assert!(!graphics_receiver_valid(&original_removed));
        assert_eq!(calls.len(), commit_count);
        assert_eq!(drafts.borrow().len(), draft_count + 1);
        block_on(queue.process()).unwrap();
        reset_plot_state();
    });
}

#[derive(Default)]
struct CancelReparentPolicy {
    source: runmat_execution::cancellation::CancellationSource,
    remaining: Cell<u8>,
    fired: Cell<bool>,
}

impl RuntimeParallelService for CancelReparentPolicy {
    fn supports(&self, _: ParallelCapability) -> bool {
        false
    }

    fn placement_resources(&self) -> RuntimeParallelResources {
        match self.remaining.get() {
            0 => {}
            1 => {
                self.remaining.set(0);
                self.fired.set(
                    self.source
                        .cancel(runmat_execution::CancellationReason::User),
                );
            }
            prior => self.remaining.set(prior - 1),
        }
        RuntimeParallelResources::default()
    }
}

#[derive(Default)]
pub(in super::super) struct Host {
    refuse: Cell<bool>,
    reparent_policy: RefCell<Option<Rc<CancelReparentPolicy>>>,
    cancel_on_stage: RefCell<Option<runmat_execution::CancellationSource>>,
    presented: Cell<usize>,
    editor_surface: Option<runmat_plot::plots::app_geometry::AppGeometrySurface>,
    editor_multiline: Cell<bool>,
    fresh_admissions: Cell<usize>,
    first_app_frames: Cell<usize>,
    pending_frame: Rc<Cell<bool>>,
    mount_explicit: Cell<bool>,
    #[cfg(feature = "app-ui")]
    menu_owner: Cell<Option<RuntimeContextLocalId>>,
    callback_flush: Cell<bool>,
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    control_wait_admissions: Cell<usize>,
    lazy_surface: Option<Rc<LazySurface>>,
    last_receiver: RefCell<Option<GraphicsReceiverRef>>,
    explicit_popup_attempts: Cell<usize>,
    retired: RefCell<Option<GraphicsReceiverRef>>,
    #[cfg(all(feature = "gui", any(windows, target_os = "macos")))]
    refuse_placement: Cell<bool>,
}

impl Host {
    #[cfg(all(feature = "app-ui", feature = "gui", not(target_arch = "wasm32")))]
    pub(in super::super) fn select_menu_owner(&self, runtime: &RuntimeContext) {
        self.menu_owner.set(Some(runtime.local_identity()));
    }

    #[cfg(all(feature = "app-ui", feature = "gui", not(target_arch = "wasm32")))]
    pub(in super::super) fn set_mount_explicit_figures(&self, mount: bool) {
        self.mount_explicit.set(mount);
    }

    pub(in super::super) fn refuse_scene_updates(&self, refuse: bool) {
        self.refuse.set(refuse);
    }

    pub(in super::super) fn presented_scene_count(&self) -> usize {
        self.presented.get()
    }

    pub(in super::super) fn explicit_popup_attempts(&self) -> usize {
        self.explicit_popup_attempts.get()
    }

    #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
    pub(in super::super) fn enable_callback_flush(&self) {
        self.callback_flush.set(true);
    }
}

struct CallbackFlush {
    completion: RuntimeServiceFuture<BuiltinResult<GraphicsFlushReceipt>>,
    disposition: GraphicsFlushDisposition,
}

impl Future for CallbackFlush {
    type Output = BuiltinResult<GraphicsFlushReceipt>;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        self.disposition = GraphicsFlushDisposition::Indeterminate;
        let outcome = self.completion.as_mut().poll(context);
        if matches!(&outcome, Poll::Ready(Ok(_))) {
            self.disposition = GraphicsFlushDisposition::Published;
        }
        outcome
    }
}

impl RuntimeGraphicsFlushOperation for CallbackFlush {
    fn disposition(&self) -> GraphicsFlushDisposition {
        self.disposition
    }
    fn abandon(self: Pin<&mut Self>) -> GraphicsFlushDisposition {
        self.disposition
    }
}

#[derive(Default)]
struct LazySurface {
    dormant: Cell<bool>,
    pending: Cell<bool>,
    requests: Cell<usize>,
    abandoned: Cell<usize>,
    committed: Cell<usize>,
}

struct SurfaceReservation {
    host: Rc<LazySurface>,
    committed: bool,
}

impl RuntimeFreshAppFigureReservation for SurfaceReservation {
    fn check_presented(
        &self,
        _: &RuntimeContext,
        receiver: &GraphicsReceiverRef,
    ) -> BuiltinResult<()> {
        assert!(graphics_receiver_valid(receiver));
        Ok(())
    }

    fn commit(mut self: Box<Self>) {
        self.committed = true;
        self.host.dormant.set(false);
        self.host.committed.set(self.host.committed.get() + 1);
    }
}

impl Drop for SurfaceReservation {
    fn drop(&mut self) {
        if !self.committed {
            self.host.abandoned.set(self.host.abandoned.get() + 1);
        }
    }
}

impl RuntimeGraphicsPresentationService for Host {
    #[cfg(feature = "app-ui")]
    fn admits_app_controls(&self, runtime: &RuntimeContext) -> bool {
        self.menu_owner.get() == Some(runtime.local_identity())
    }

    fn prepare_explicit_context_popup<'a>(
        &'a self,
        _: &'a RuntimeContext,
        request: runmat_plot::plots::app_geometry::ProgrammaticContextPopup,
    ) -> BuiltinResult<crate::context::RuntimeContextPopupCompletion<'a>> {
        use runmat_plot::plots::app_geometry::{
            AppFrameGeometry, AppGeometrySurface, ProgrammaticPopupReceipt as Receipt,
            ProgrammaticPopupResolution as Resolved,
        };
        if !self
            .last_receiver
            .borrow()
            .as_ref()
            .is_some_and(|figure| figure.shares_lease(request.figure()))
            || !super::super::figure_scene_is_current(request.figure(), request.scene())
        {
            return Err(failure(
                "open",
                "fixture received an unpresented or foreign Figure",
            ));
        }
        Ok(Box::pin(async move {
            let surface = AppGeometrySurface::default();
            let mut geometry = AppFrameGeometry::default();
            geometry.record_figure_viewport([0., 0., 100., 100.]);
            assert!(surface.presented(
                surface.begin(request.figure(), request.scene()).unwrap(),
                geometry
            ));
            self.explicit_popup_attempts
                .set(self.explicit_popup_attempts.get() + 1);
            Ok(match request.resolve(&surface) {
                Resolved::OutsideFigure => Receipt::OutsideFigure,
                Resolved::NoVisibleItems => Receipt::NoVisibleItems,
                // This fixture owns exact bindings and geometry; it cannot
                // report a real native or browser popup paint.
                Resolved::Prepared(_) | Resolved::Withdraw(_) | Resolved::Retired => {
                    Receipt::Unavailable
                }
            })
        }))
    }

    fn supports_app_editor_input(
        &self,
        mode: runmat_plot::plots::app_control::AppEditorInputMode,
    ) -> bool {
        mode == runmat_plot::plots::app_control::AppEditorInputMode::SingleLine
            || (self.editor_surface.is_some() && self.editor_multiline.get())
    }

    fn mounts_explicit_app_figures(&self) -> bool {
        self.mount_explicit.get()
    }

    fn is_selected_for_presentation(&self) -> bool {
        self.lazy_surface
            .as_ref()
            .is_none_or(|host| !host.dormant.get())
    }

    fn flush(&self, _: GraphicsFlushRequest) -> Pin<Box<dyn RuntimeGraphicsFlushOperation>> {
        panic!("control must use selected presentation");
    }

    fn prepare_flush_in_context(
        &self,
        runtime: &RuntimeContext,
        request: GraphicsFlushRequest,
    ) -> BuiltinResult<Pin<Box<dyn RuntimeGraphicsFlushOperation>>> {
        use crate::context::GraphicsCallbackPolicy;
        // A presentation that defers callbacks (`open` of a context menu
        // presents before its popup) runs at any time; a flush that runs
        // queued callbacks is expected only where the test enables it.
        assert!(
            self.callback_flush.get() || request.callbacks == GraphicsCallbackPolicy::Defer,
            "unexpected conventional Figure flush"
        );
        #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
        let runtime = runtime.clone();
        #[cfg(not(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host)))]
        let _ = runtime;
        let completion = Box::pin(async move {
            let callbacks = match request.callbacks {
                #[cfg(not(any(
                    all(feature = "gui", not(target_arch = "wasm32")),
                    runmat_surface_host
                )))]
                GraphicsCallbackPolicy::Process => {
                    unreachable!("headless test hosts only defer callbacks")
                }
                #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
                GraphicsCallbackPolicy::Process => {
                    runtime
                        .service_ports()
                        .graphics_callback_queue()
                        .and_then(crate::context::WeakRuntimeGraphicsCallbackQueue::upgrade)
                        .expect("selected callback queue")
                        .process_selected_drawnow(&runtime)
                        .await
                        .map_err(crate::context::GraphicsCallbackDriveError::into_runtime_error)?;
                    GraphicsCallbackReceipt::Processed
                }
                GraphicsCallbackPolicy::Defer => GraphicsCallbackReceipt::Deferred,
            };
            Ok(GraphicsFlushReceipt {
                presentation: GraphicsPresentation::NoFigure,
                callbacks,
            })
        });
        Ok(Box::pin(CallbackFlush {
            completion,
            disposition: GraphicsFlushDisposition::NotPublished,
        }))
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    fn prepare_native_app_control_wait<'a>(
        &'a self,
        runtime: &'a RuntimeContext,
        request: crate::context::NativeAppControlWaitRequest,
    ) -> BuiltinResult<crate::context::NativeFigureWaitCompletion<'a>> {
        request.check(runtime)?;
        let (figure, scene) = request.parent_scene();
        assert!(figure_scene_is_current(figure, scene));
        self.control_wait_admissions
            .set(self.control_wait_admissions.get() + 1);
        Ok(Box::pin(request.observe(runtime)))
    }
    fn admit_scene_update(&self, _: &RuntimeGraphicsSceneProposal) -> BuiltinResult<()> {
        if self.refuse.get() {
            Err(failure("test", "selected host refused a prepared scene"))
        } else {
            if let Some(policy) = self.reparent_policy.borrow_mut().take() {
                // One post-admission check materializes the scene. A move out
                // of a grid needs no new layout lease; the next check is the
                // final precommit allocation policy query.
                policy.remaining.set(2);
            }
            Ok(())
        }
    }
    fn admit_fresh_app_figure(
        &self,
        _: &RuntimeContext,
        retained_bytes: usize,
    ) -> BuiltinResult<()> {
        assert!(retained_bytes > 0);
        self.fresh_admissions.set(self.fresh_admissions.get() + 1);
        if self.refuse.get() {
            return Err(failure("test", "selected host cannot open another Figure"));
        }
        Ok(())
    }
    fn prepare_fresh_app_figure(
        &self,
        runtime: &RuntimeContext,
        retained_bytes: usize,
    ) -> BuiltinResult<Option<RuntimeFreshAppFigurePreparation>> {
        self.admit_fresh_app_figure(runtime, retained_bytes)?;
        Ok(self.lazy_surface.clone().map(|host| {
            Box::pin(async move {
                host.requests.set(host.requests.get() + 1);
                let reservation: Box<dyn RuntimeFreshAppFigureReservation> =
                    Box::new(SurfaceReservation {
                        host: host.clone(),
                        committed: false,
                    });
                std::future::poll_fn(|_| {
                    if host.pending.get() {
                        Poll::Pending
                    } else {
                        Poll::Ready(())
                    }
                })
                .await;
                Ok(reservation)
            }) as RuntimeFreshAppFigurePreparation
        }))
    }
    fn present_scene_update(
        &self,
        scene: RuntimeGraphicsScene,
    ) -> BuiltinResult<Pin<Box<dyn RuntimeGraphicsFlushOperation>>> {
        self.presented.set(self.presented.get() + 1);
        let _ = self.last_receiver.replace(Some(scene.receiver().clone()));
        if let Some(surface) = &self.editor_surface {
            if surface.preserves_editor_on(scene.receiver(), scene.scene()) {
                let mut geometry = runmat_plot::plots::app_geometry::AppFrameGeometry::default();
                for frame in scene.figure().app_control_frames() {
                    let _ = scene.record_app_editor_region(
                        &mut geometry,
                        frame.slot,
                        [0., 0., 100., 22.],
                    );
                }
                let attempt = surface.begin(scene.receiver(), scene.scene()).unwrap();
                assert!(surface.presented(attempt, geometry));
            } else {
                surface.invalidate();
            }
        }
        Ok(Box::pin(Paint {
            published: false,
            pending: self.pending_frame.clone(),
        }))
    }
    fn prepare_app_editor_successor(
        &self,
        _: &RuntimeContext,
        original: &runmat_plot::plots::app_geometry::AppEditorReceipt,
        successor: &runmat_value::GraphicsSceneLease,
    ) -> Option<runmat_plot::plots::app_geometry::AppEditorSceneContinuation> {
        self.editor_surface
            .as_ref()?
            .prepare_editor_successor(original, successor)
    }
    fn present_fresh_app_figure(
        &self,
        scene: RuntimeGraphicsScene,
    ) -> BuiltinResult<Pin<Box<dyn RuntimeGraphicsFlushOperation>>> {
        if scene.figure().kind() == FigureKind::Plot {
            assert!(scene
                .figure()
                .app_control_frames()
                .iter()
                .all(|frame| { frame.kind.has_tab_header() || frame.kind == AppControlKind::Tab }));
        } else {
            assert_eq!(scene.figure().kind(), FigureKind::Ui);
        }
        self.first_app_frames.set(self.first_app_frames.get() + 1);
        self.present_scene_update(scene)
    }
    fn stage_scene(&self, _: GraphicsReceiverRef) -> BuiltinResult<GraphicsSceneStaging> {
        if let Some(source) = self.cancel_on_stage.borrow_mut().take() {
            assert!(source.cancel(runmat_execution::CancellationReason::User));
        }
        Ok(GraphicsSceneStaging::DeferredToFlush)
    }
    fn retire_scene(&self, receiver: &GraphicsReceiverRef) {
        let _ = self.retired.replace(Some(receiver.clone()));
    }
    #[cfg(all(feature = "gui", any(windows, target_os = "macos")))]
    fn admit_fresh_native_figure_placement(
        &self,
        runtime: &RuntimeContext,
        retained_bytes: usize,
    ) -> BuiltinResult<()> {
        self.admit_fresh_app_figure(runtime, retained_bytes)
    }
    #[cfg(all(feature = "gui", any(windows, target_os = "macos")))]
    fn prepare_native_figure_placement<'a>(
        &'a self,
        runtime: &'a RuntimeContext,
        request: crate::context::NativeFigurePlacementRequest,
    ) -> BuiltinResult<crate::context::NativeFigurePlacementCompletion<'a>> {
        request.check(runtime)?;
        assert!(self
            .last_receiver
            .borrow()
            .as_ref()
            .is_some_and(|presented| presented.shares_lease(request.receiver())));
        assert_ne!(
            request.receiver().kind(),
            GraphicsReceiverKind::Figure {
                figure: current_figure_handle().as_u32(),
            }
        );
        if self.refuse_placement.get() {
            return Err(failure(
                "test",
                "host refused to move the provisional Figure",
            ));
        }
        let receipt = crate::context::NativeFigurePlacementReceipt::Win32 {
            outer_rect: [0, 0, 640, 480],
            content_pixels: Some([16.0, 34.0, 608.0, 425.0]),
        };
        Ok(Box::pin(async move {
            request.check(runtime)?;
            Ok(receipt)
        }))
    }
}

#[derive(Debug)]
struct CallbackSource;

impl SourceEvaluationProvenance for CallbackSource {
    fn source_id(&self) -> runmat_types::SourceId {
        runmat_types::SourceId(78)
    }
}

#[derive(Clone)]
struct EvaluateCallback {
    calls: Rc<Cell<usize>>,
    close: Rc<RefCell<Option<GraphicsReceiverRef>>>,
}

impl RuntimeSourceEvaluationService for EvaluateCallback {
    fn bind_background_authority(&self) -> BuiltinResult<Rc<dyn RuntimeSourceEvaluationService>> {
        Ok(Rc::new(self.clone()))
    }

    fn capture_session_source(
        &self,
        runtime: &RuntimeContext,
        source: Arc<str>,
        label: Arc<str>,
        outputs: usize,
    ) -> BuiltinResult<SessionSourceEvaluation> {
        Ok(SessionSourceEvaluation::capture(
            runtime,
            source,
            Rc::new(CallbackSource),
            label,
            outputs,
        ))
    }

    fn evaluate_session_source(
        &self,
        runtime: RuntimeContext,
        request: SessionSourceEvaluation,
    ) -> RuntimeServiceFuture<BuiltinResult<crate::execution::RootedValueSequence>> {
        self.calls.set(self.calls.get() + 1);
        use runmat_types::standard::{UI_GRID_LAYOUT, UI_LABEL, UI_TAB, UI_TAB_GROUP};
        let selected = match request.source() {
            "clear_visible_label" => {
                Some((UI_LABEL, "clear_visible_label", "<label DeleteFcn>", true))
            }
            "clear_protected_label" => {
                Some((UI_LABEL, "clear_protected_label", "<label DeleteFcn>", true))
            }
            "clear_visible_grid" => Some((
                UI_GRID_LAYOUT,
                "clear_visible_grid",
                "<grid DeleteFcn>",
                true,
            )),
            "clear_protected_grid" => Some((
                UI_GRID_LAYOUT,
                "clear_protected_grid",
                "<grid DeleteFcn>",
                true,
            )),
            "group_create" => Some((
                UI_TAB_GROUP,
                "lifecycle_group",
                "<tabgroup CreateFcn>",
                false,
            )),
            "group_delete" => Some((
                UI_TAB_GROUP,
                "lifecycle_group",
                "<tabgroup DeleteFcn>",
                true,
            )),
            "first_tab_create" => Some((UI_TAB, "lifecycle_first", "<tab CreateFcn>", false)),
            "first_tab_delete" => Some((UI_TAB, "lifecycle_first", "<tab DeleteFcn>", true)),
            "second_tab_delete" => Some((UI_TAB, "lifecycle_second", "<tab DeleteFcn>", true)),
            _ => None,
        };
        if let Some((class, tag, origin, deleting)) = selected {
            assert_eq!(request.source_label(), origin);
            return Box::pin(async move {
                let selection = {
                    let guard = registry();
                    let receiver = guard
                        .figures
                        .values()
                        .flat_map(|state| state.app_controls.values())
                        .find(|entry| {
                            entry.class == class
                                && entry.owner == runtime.local_identity()
                                && entry.properties.tag.as_deref() == Some(tag)
                        })
                        .expect("the exact control is live throughout its lifecycle callback");
                    GraphicsPropertySelection::capture_in_registry(
                        receiver.receiver.clone(),
                        &guard,
                    )
                    .unwrap()
                };
                assert_eq!(
                    read(Some(&runtime), &selection, Some("BeingDeleted"), "get")?,
                    Value::Bool(deleting),
                );
                if deleting {
                    let value =
                        graphics_receiver::graphics_receiver_object(selection.receiver().clone())
                            .unwrap()
                            .unwrap();
                    // A deletion callback must not be able to re-enter its reservation.
                    assert!(try_delete(Some(&runtime), &value).await?);
                }
                assert!(graphics_receiver_valid(selection.receiver()));
                Ok(crate::execution::RootedValueSequence::empty())
            });
        }
        let close = match request.source() {
            "42" => None,
            "close(gcf)" => Some(
                self.close
                    .borrow_mut()
                    .take()
                    .expect("selected callback Figure"),
            ),
            source => panic!("unexpected callback source: {source}"),
        };
        Box::pin(async move {
            if let Some(receiver) = close {
                runtime
                    .scope(async { close_figure_receiver("close", &receiver) })
                    .await?;
            }
            Ok(crate::execution::RootedValueSequence::empty())
        })
    }
}

struct Paint {
    published: bool,
    pending: Rc<Cell<bool>>,
}
impl Future for Paint {
    type Output = BuiltinResult<GraphicsFlushReceipt>;
    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
        if self.pending.get() {
            return Poll::Pending;
        }
        self.published = true;
        Poll::Ready(Ok(GraphicsFlushReceipt {
            presentation: GraphicsPresentation::Presented,
            callbacks: GraphicsCallbackReceipt::Deferred,
        }))
    }
}
impl RuntimeGraphicsFlushOperation for Paint {
    fn disposition(&self) -> GraphicsFlushDisposition {
        if self.published {
            GraphicsFlushDisposition::Published
        } else {
            GraphicsFlushDisposition::NotPublished
        }
    }
    fn abandon(self: Pin<&mut Self>) -> GraphicsFlushDisposition {
        self.disposition()
    }
}

/// An app callback that plots into its own Figure (the Figure's scene
/// advances through an ordinary registry transaction, as `surf(ax, ...)`
/// does) and then updates a control keeps its authority. Each later gesture
/// runs its callback; the session never records an indeterminate invocation.
#[test]
fn app_callbacks_that_plot_into_their_figure_run_on_every_gesture() {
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
        let parent =
            futures::executor::block_on(crate::builtins::plotting::uifigure::uifigure_builtin(
                Some(runtime.clone()),
                crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
            ))
            .unwrap();
        let control = futures::executor::block_on(create(
            &runtime,
            parent.value(),
            AppControlFrame::defaults(0, AppControlKind::StateButton { value: true }),
        ))
        .unwrap();
        let control_selection = selected(control.value());
        let handle = control_selection.figure_handle();
        let received = Rc::new(Cell::new(0_u32));
        let ingress = attach_button_response(&runtime, control.value(), {
            let received = received.clone();
            let control = control.value().clone();
            Rc::new(move |callback, _event, _payload| {
                let received = received.clone();
                let control = control.clone();
                Box::pin(async move {
                    // A plotting builtin's own registry transaction.
                    {
                        let mut guard = registry();
                        let _ = get_state_mut(&mut guard, handle);
                    }
                    let count = received.get() + 1;
                    set(
                        Some(&callback),
                        &selected(&control),
                        FunctionArgumentView::from_slice(&[
                            Value::string("Text"),
                            Value::string(format!("run {count}")),
                        ]),
                        "test",
                    )
                    .await?;
                    received.set(count);
                    Ok(GraphicsCallbackResult::Completed)
                })
            })
        })
        .unwrap();
        for expected in 1..=3_u32 {
            // Each callback publishes a new scene; select the control in it.
            let control_selection = selected(control.value());
            let scene = {
                let guard = registry();
                control_selection
                    .validate(&guard)
                    .unwrap()
                    .scene_lease
                    .clone()
            };
            let event = GraphicsCallbackHostEvent {
                figure: handle.as_u32(),
                kind: GraphicsCallbackKind::AppButtonValueChanged,
                position: None,
            };
            let payload = GraphicsCallbackRolePayload::AppButton {
                figure: control_selection.figure_receiver().clone(),
                scene,
                control: control_selection.receiver().clone(),
                choice: None,
            };
            let receipt = ingress.request_bound(event, payload).unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(receipt),
                Ok(GraphicsCallbackResult::Completed)
            );
            assert_eq!(received.get(), expected);
            assert!(ingress.is_live());
        }
        assert_eq!(
            read(
                Some(&runtime),
                &selected(control.value()),
                Some("Text"),
                "test"
            )
            .unwrap(),
            Value::string("run 3")
        );

        // A classic pop-up menu (`uicontrol(..., 'Style', 'popupmenu')`):
        // each item pick reaches its callback, which plots and then reads
        // the picked Value, as `cmapMenu.Callback = update` does.
        let popup = futures::executor::block_on(create(
            &runtime,
            parent.value(),
            AppControlFrame::defaults(1, AppControlKind::PopupMenu),
        ))
        .unwrap();
        let items = Value::Cell(
            runmat_value::CellArray::new(
                ["hot", "turbo", "parula"]
                    .into_iter()
                    .map(|name| Value::CharArray(runmat_value::CharArray::new_row(name)))
                    .collect(),
                1,
                3,
            )
            .unwrap(),
        );
        futures::executor::block_on(set(
            Some(&runtime),
            &selected(popup.value()),
            FunctionArgumentView::from_slice(&[Value::string("String"), items]),
            "test",
        ))
        .unwrap();
        let picked = Rc::new(RefCell::new(Vec::<Value>::new()));
        let popup_ingress = attach_button_response(&runtime, popup.value(), {
            let picked = picked.clone();
            let popup = popup.value().clone();
            Rc::new(move |callback, _event, _payload| {
                let picked = picked.clone();
                let popup = popup.clone();
                Box::pin(async move {
                    {
                        let mut guard = registry();
                        let _ = get_state_mut(&mut guard, handle);
                    }
                    let value = read(Some(&callback), &selected(&popup), Some("Value"), "test")?;
                    picked.borrow_mut().push(value);
                    Ok(GraphicsCallbackResult::Completed)
                })
            })
        })
        .unwrap();
        for index in [2_u32, 1] {
            let popup_selection = selected(popup.value());
            let scene = {
                let guard = registry();
                popup_selection
                    .validate(&guard)
                    .unwrap()
                    .scene_lease
                    .clone()
            };
            let payload = GraphicsCallbackRolePayload::AppButton {
                figure: popup_selection.figure_receiver().clone(),
                scene,
                control: popup_selection.receiver().clone(),
                choice: Some(runmat_value::GraphicsAppControlChoice::Item {
                    index,
                    toggle: false,
                    extend: false,
                }),
            };
            let event = GraphicsCallbackHostEvent {
                figure: handle.as_u32(),
                kind: GraphicsCallbackKind::AppButtonValueChanged,
                position: None,
            };
            let ticket = popup_ingress.request_bound(event, payload).unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(ticket),
                Ok(GraphicsCallbackResult::Completed)
            );
        }
        assert_eq!(
            picked.borrow().len(),
            2,
            "each pick runs the pop-up callback after the earlier callbacks plotted"
        );
    });
}

#[cfg(all(feature = "gui", any(windows, target_os = "macos")))]
#[test]
fn implicit_placement_selects_a_new_figure_only_after_host_completion() {
    let _registry = lock_plot_test_registry();
    runmat_gc::gc_test_context(|| {
        reset_plot_state();
        let host = Rc::new(Host::default());
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default().with_graphics_presentation(host.clone()),
                );
        let _scope = runtime.enter();
        let _app_figure =
            futures::executor::block_on(crate::builtins::plotting::uifigure::uifigure_builtin(
                Some(runtime.clone()),
                crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
            ))
            .unwrap();
        let previous = current_figure_handle();
        let place =
            |args: &[Value]| futures::executor::block_on(runtime.place_native_figure_call(args));
        assert!(place(&[Value::from("invalid")]).is_err());
        assert_eq!(host.fresh_admissions.get(), 0);

        host.refuse_placement.set(true);
        assert!(place(&[Value::from("west")]).is_err());
        let abandoned = host.last_receiver.borrow().clone().unwrap();
        assert!(!graphics_receiver_valid(&abandoned));
        assert!(host
            .retired
            .borrow()
            .as_ref()
            .unwrap()
            .shares_lease(&abandoned));
        assert_eq!(previous, current_figure_handle());

        host.refuse_placement.set(false);
        assert!(place(&[]).is_ok());
        let completed = host.last_receiver.borrow().clone().unwrap();
        assert!(implicit_native_figure_receiver(None)
            .unwrap()
            .shares_lease(&completed));
        assert!(!abandoned.shares_lease(&completed));
        assert_eq!(host.fresh_admissions.get(), 2);
        let handle = current_figure_handle();
        assert_eq!(
            figure_property_snapshot_alias(handle, false)
                .unwrap()
                .position,
            [16.0, 34.0, 608.0, 425.0],
        );
        assert_eq!(
            GraphicsPropertySelection::capture(completed.clone())
                .unwrap()
                .figure_snapshot(false)
                .unwrap()
                .position,
            [16.0, 34.0, 608.0, 425.0],
        );
        reset_plot_state();
    });
}

#[test]
fn selected_control_read_delete_and_slot_reuse_are_exact() {
    // The unoptimized async frames of this long scenario exceed the default
    // 2 MiB test thread stack.
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(selected_control_read_delete_and_slot_reuse_scenario)
        .expect("test thread")
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
}

fn selected_control_read_delete_and_slot_reuse_scenario() {
    let _registry = lock_plot_test_registry();
    runmat_gc::gc_test_context(|| {
        reset_plot_state();
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let limit = std::num::NonZeroUsize::new(8).unwrap();
        let queue = RuntimeGraphicsCallbackQueue::new_for_selected(&runtime, limit, limit);
        let executions = Rc::new(std::cell::Cell::new(0));
        let close_on_callback = Rc::new(RefCell::new(None));
        let lazy_surface = Rc::new(LazySurface::default());
        let host = Rc::new(Host {
            lazy_surface: Some(lazy_surface.clone()),
            ..Host::default()
        });
        let runtime = runtime.with_service_ports(
            RuntimeServicePorts::default()
                .with_graphics_presentation(host.clone())
                .with_graphics_callback_queue(queue.downgrade())
                .with_source_evaluation(Rc::new(EvaluateCallback {
                    calls: executions.clone(),
                    close: close_on_callback.clone(),
                })),
        );
        let _scope = runtime.enter();
        let parent =
            futures::executor::block_on(crate::builtins::plotting::uifigure::uifigure_builtin(
                Some(runtime.clone()),
                crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
            ))
            .unwrap();
        let build = || {
            futures::executor::block_on(create(
                &runtime,
                parent.value(),
                AppControlFrame::defaults(0, AppControlKind::StateButton { value: true }),
            ))
            .unwrap()
        };
        let control = build();
        use super::super::app_menu::{self, Role};
        let context = futures::executor::block_on(app_menu::construct(
            &runtime,
            Role::Context,
            FunctionArgumentView::from_slice(std::slice::from_ref(parent.value())),
        ))
        .unwrap();
        let _row = futures::executor::block_on(app_menu::construct(
            &runtime,
            Role::Item,
            FunctionArgumentView::from_slice(&[
                context.value().clone(),
                Value::from("Text"),
                Value::from("Control action"),
            ]),
        ))
        .unwrap();
        let set_attachment = |target: &Value, value: &Value| {
            let args = [Value::from("ContextMenu"), value.clone()];
            futures::executor::block_on(
                super::super::super::properties::set_receiver_properties_with_runtime(
                    Some(&runtime),
                    target,
                    FunctionArgumentView::from_slice(&args),
                    "set",
                ),
            )
        };
        let attach = |target: &Value| set_attachment(target, context.value());
        let read_attachment = |target: &Value| {
            futures::executor::block_on(super::super::super::properties::get_receiver_properties(
                target,
                Some("ContextMenu"),
                "get",
            ))
            .unwrap()
            .unwrap()
        };
        let empty = read_attachment(control.value());
        let Value::ObjectArray(array) = &empty else {
            panic!("an unattached control has a graphics placeholder");
        };
        assert!(array
            .class_name()
            .is(runmat_types::standard::GRAPHICS_PLACEHOLDER));
        assert_eq!(array.shape(), &[0, 0]);
        attach(parent.value()).unwrap();
        attach(control.value()).unwrap();
        assert_eq!(read_attachment(control.value()), context.value().clone());
        assert_eq!(read_attachment(parent.value()), context.value().clone());
        set_attachment(control.value(), &empty).unwrap();
        assert_eq!(read_attachment(control.value()), empty);
        assert_eq!(read_attachment(parent.value()), context.value().clone());
        attach(control.value()).unwrap();
        let root = selected(context.value()).receiver().clone();
        let original = selected(control.value());
        assert_eq!(
            app_menu::selected_context(&runtime, &original).unwrap(),
            Some(root.clone())
        );
        let popup = app_menu::project_context(&runtime, &original)
            .unwrap()
            .unwrap();
        assert_eq!(popup.rows()[0].text, "Control action");
        assert!(popup.is_current(&runtime));
        let args = crate::call::BuiltinArguments::from_borrowed(
            std::slice::from_ref(control.value()),
            Some(&runtime),
        )
        .unwrap();
        let old_request = wait::AppControlWaitRequest::prepare(&runtime, args)
            .unwrap()
            .unwrap();
        let successor_invocation = runtime.clone().with_cancellation_token(
            runmat_execution::cancellation::CancellationSource::new().token(),
        );
        assert!(old_request.check(&successor_invocation).is_err());
        drop(old_request);
        let wait = |args: &[Value]| {
            let runtime = &runtime;
            let args = crate::call::BuiltinArguments::from_borrowed(args, Some(runtime)).unwrap();
            Box::pin(async move {
                #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
                {
                    runtime.wait_for_selected_app_control_arguments(args).await
                }
                #[cfg(not(all(feature = "gui", not(target_arch = "wasm32"))))]
                {
                    match wait::AppControlWaitRequest::prepare(runtime, args)? {
                        Some(request) => request.observe(runtime).await,
                        None => Ok(FigureWaitOutcome::Retired),
                    }
                }
            })
        };
        #[derive(Default)]
        struct WaitWake(std::sync::atomic::AtomicUsize);
        impl std::task::Wake for WaitWake {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let wakes = Arc::new(WaitWake::default());
        let waker = std::task::Waker::from(wakes.clone());
        let count_wakes = || wakes.0.load(std::sync::atomic::Ordering::Relaxed);
        let poll_wait = |wait: Pin<&mut dyn Future<Output = BuiltinResult<FigureWaitOutcome>>>| {
            wait.poll(&mut Context::from_waker(&waker))
        };
        let mut retired_wait = wait(std::slice::from_ref(control.value()));
        assert!(poll_wait(retired_wait.as_mut()).is_pending());
        assert_eq!(
            read(Some(&runtime), &original, Some("Value"), "test").unwrap(),
            Value::Bool(true)
        );
        futures::executor::block_on(set(
            Some(&runtime),
            &original,
            FunctionArgumentView::from_slice(&[
                Value::string("HandleVisibility"),
                Value::string("callback"),
            ]),
            "test",
        ))
        .unwrap();
        // The callback-only control drops out of discovery, while the Figure's
        // independently owned ContextMenu keeps its default handle visibility.
        assert_eq!(
            read_figure_children(&runtime, &selected(parent.value()), "test")
                .unwrap()
                .unwrap()
                .value(),
            context.value(),
        );
        let received = Rc::new(std::cell::Cell::new(0_u32));
        let ingress = attach_button_response(&runtime, control.value(), {
            let received = received.clone();
            let parent = parent.value().clone();
            let control = control.value().clone();
            let context = context.value().clone();
            Rc::new(move |callback, event, payload| {
                assert_eq!(event.kind, GraphicsCallbackKind::AppButtonValueChanged);
                assert!(matches!(
                    payload,
                    GraphicsCallbackRolePayload::AppButton { .. }
                ));
                let children = read_figure_children(&callback, &selected(&parent), "test")
                    .unwrap()
                    .unwrap();
                let Value::ObjectArray(children) = children.value() else {
                    panic!("the callback sees both the menu and its control sibling");
                };
                assert_eq!(children.data(), &[context.clone(), control.clone()]);
                received.set(received.get() + 1);
                Box::pin(async { Ok(GraphicsCallbackResult::Completed) })
            })
        })
        .unwrap();
        let scene = {
            let guard = registry();
            original.validate(&guard).unwrap().scene_lease.clone()
        };
        let event = GraphicsCallbackHostEvent {
            figure: original.figure_handle().as_u32(),
            kind: GraphicsCallbackKind::AppButtonValueChanged,
            position: None,
        };
        let payload = GraphicsCallbackRolePayload::AppButton {
            figure: original.figure_receiver().clone(),
            scene,
            control: original.receiver().clone(),
            choice: None,
        };
        let receipt = ingress.request_bound(event, payload.clone()).unwrap();
        futures::executor::block_on(queue.process()).unwrap();
        assert_eq!(
            futures::executor::block_on(receipt),
            Ok(GraphicsCallbackResult::Completed)
        );
        assert_eq!(received.get(), 1);
        let retired_receipt = ingress.request_bound(event, payload).unwrap();
        let alias = control.value().clone();
        let before_delete = app_menu::project_context(&runtime, &selected(&alias))
            .unwrap()
            .unwrap();
        assert!(futures::executor::block_on(try_delete(Some(&runtime), &alias)).unwrap());
        assert!(!before_delete.is_current(&runtime));
        assert!(!graphics_receiver_valid(original.receiver()));
        assert!(attach(&alias).is_err());
        let successor = build();
        let successor = selected(successor.value());
        assert_eq!(successor.receiver().kind(), original.receiver().kind());
        assert!(!successor.receiver().shares_lease(original.receiver()));
        assert!(app_menu::selected_context(&runtime, &successor)
            .unwrap()
            .is_none());
        assert_eq!(
            app_menu::selected_context(&runtime, &selected(parent.value())).unwrap(),
            Some(root)
        );
        assert_eq!(count_wakes(), 1);
        assert!(matches!(
            poll_wait(retired_wait.as_mut()),
            Poll::Ready(Ok(FigureWaitOutcome::Retired))
        ));
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        let admissions = host.control_wait_admissions.get();
        assert!(matches!(
            poll_wait(wait(std::slice::from_ref(&alias)).as_mut()),
            Poll::Ready(Ok(FigureWaitOutcome::Retired))
        ));
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        assert_eq!(host.control_wait_admissions.get(), admissions);
        let foreign =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let foreign_args = crate::call::BuiltinArguments::from_borrowed(
            std::slice::from_ref(&alias),
            Some(&foreign),
        )
        .unwrap();
        assert!(wait::AppControlWaitRequest::prepare(&foreign, foreign_args).is_err());
        futures::executor::block_on(queue.process()).unwrap();
        assert_eq!(
            futures::executor::block_on(retired_receipt),
            Err(GraphicsCallbackHostFailure::Retired)
        );
        assert_eq!(received.get(), 1);
        assert!(futures::executor::block_on(try_delete(Some(&runtime), &alias)).is_err());
        assert!(graphics_receiver_valid(successor.receiver()));

        let control = futures::executor::block_on(create_button(
            &runtime,
            FunctionArgumentView::from_slice(&[
                parent.value().clone(),
                Value::from("state"),
                Value::from("Text"),
                Value::from("Ready"),
                Value::from("ValueChangedFcn"),
                Value::from("42"),
            ]),
        ))
        .unwrap();
        let before_set = selected(control.value());
        assert_eq!(
            read(Some(&runtime), &before_set, Some("Text"), "test").unwrap(),
            Value::from("Ready")
        );
        let mut equality_wait = wait(&[
            control.value().clone(),
            Value::from("Value"),
            Value::from("on"),
        ]);
        assert!(poll_wait(equality_wait.as_mut()).is_pending());
        let set_value = |value| {
            futures::executor::block_on(
                crate::builtins::plotting::properties::set_receiver_properties_with_runtime(
                    Some(&runtime),
                    control.value(),
                    FunctionArgumentView::from_slice(&[Value::from("Value"), Value::Bool(value)]),
                    "set",
                ),
            )
        };
        host.refuse.set(true);
        assert!(set_value(true).is_err());
        host.refuse.set(false);
        assert!(poll_wait(equality_wait.as_mut()).is_pending());
        set_value(false).unwrap().unwrap();
        assert!(poll_wait(equality_wait.as_mut()).is_pending());
        assert_eq!(count_wakes(), 1);
        set_value(true).unwrap().unwrap();
        assert_eq!(count_wakes(), 2);
        assert!(matches!(
            poll_wait(equality_wait.as_mut()),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        // A matching current value completes immediately. Change-only waits
        // span the same original handle's later callback-driven scene edit.
        let mut current_value = wait(&[
            control.value().clone(),
            Value::from("Value"),
            Value::Bool(true),
        ]);
        assert!(matches!(
            poll_wait(current_value.as_mut()),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        let mut change_wait = wait(&[control.value().clone(), Value::from("Value")]);
        assert!(poll_wait(change_wait.as_mut()).is_pending());
        assert_eq!(
            executions.get(),
            0,
            "programmatic assignment does not fire the callback"
        );
        assert!(before_set.ensure_current().is_err());
        let current = selected(control.value());
        let GraphicsReceiverKind::AppControl { slot, .. } = current.receiver().kind() else {
            panic!("expected a live app control");
        };
        let scene = {
            let guard = registry();
            current.validate(&guard).unwrap().scene_lease.clone()
        };
        let ticket = request_activation(current.figure_receiver(), &scene, slot)
            .unwrap()
            .unwrap();
        futures::executor::block_on(queue.process()).unwrap();
        assert_eq!(
            futures::executor::block_on(ticket),
            Ok(GraphicsCallbackResult::Completed)
        );
        assert_eq!(executions.get(), 1);
        assert_eq!(count_wakes(), 3);
        assert!(matches!(
            poll_wait(change_wait.as_mut()),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        assert_eq!(host.control_wait_admissions.get(), 4);
        let current = selected(control.value());
        assert_eq!(
            read(Some(&runtime), &current, Some("Value"), "test").unwrap(),
            Value::Bool(false)
        );
        assert!(request_activation(current.figure_receiver(), &scene, slot).is_err());

        // Tag and HandleVisibility change only the language entry. Their
        // waits latch at that commit; another property write does not wake them.
        let set_property = |name: &str, value: Value| {
            futures::executor::block_on(
                crate::builtins::plotting::properties::set_receiver_properties_with_runtime(
                    Some(&runtime),
                    control.value(),
                    FunctionArgumentView::from_slice(&[Value::from(name), value]),
                    "set",
                ),
            )
            .unwrap()
            .unwrap();
        };
        let mut tag_equals = wait(&[
            control.value().clone(),
            Value::from("Tag"),
            Value::from("done"),
        ]);
        let mut tag_changes = wait(&[control.value().clone(), Value::from("tag")]);
        let mut visibility_changes =
            wait(&[control.value().clone(), Value::from("HandleVisibility")]);
        assert!(poll_wait(tag_equals.as_mut()).is_pending());
        assert!(poll_wait(tag_changes.as_mut()).is_pending());
        assert!(poll_wait(visibility_changes.as_mut()).is_pending());
        set_property("Tag", Value::from("working"));
        assert!(poll_wait(tag_equals.as_mut()).is_pending());
        assert!(matches!(
            poll_wait(tag_changes.as_mut()),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        assert!(poll_wait(visibility_changes.as_mut()).is_pending());
        set_property("Tag", Value::from("done"));
        assert!(matches!(
            poll_wait(tag_equals.as_mut()),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        let mut tag_current = wait(&[
            control.value().clone(),
            Value::from("Tag"),
            Value::string("done"),
        ]);
        assert!(matches!(
            poll_wait(tag_current.as_mut()),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        set_property("HandleVisibility", Value::from("callback"));
        assert!(matches!(
            poll_wait(visibility_changes.as_mut()),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        let mut visibility_equals = wait(&[
            control.value().clone(),
            Value::from("HandleVisibility"),
            Value::from("on"),
        ]);
        assert!(poll_wait(visibility_equals.as_mut()).is_pending());
        set_property("HandleVisibility", Value::from("on"));
        assert!(matches!(
            poll_wait(visibility_equals.as_mut()),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        assert!(wait::AppControlWaitRequest::prepare(
            &runtime,
            crate::call::BuiltinArguments::from_borrowed(
                &[
                    control.value().clone(),
                    Value::from("HandleVisibility"),
                    Value::from("sometimes"),
                ],
                Some(&runtime),
            )
            .unwrap(),
        )
        .is_err());

        let fresh_count = host.fresh_admissions.get();
        let presented = host.presented.get();
        assert!(futures::executor::block_on(create_check_box(
            &runtime,
            FunctionArgumentView::from_slice(&[Value::from("Value"), Value::from("on")]),
        ))
        .is_err());
        assert_eq!(host.fresh_admissions.get(), fresh_count);
        assert_eq!(host.presented.get(), presented);
        let default_check_box = futures::executor::block_on(create_check_box(
            &runtime,
            FunctionArgumentView::from_slice(&[]),
        ))
        .unwrap();
        let default_check_box = selected(default_check_box.value());
        assert_ne!(default_check_box.figure_handle(), current.figure_handle());
        assert_eq!(current_figure_handle(), default_check_box.figure_handle());
        for (property, expected) in [
            (
                "Type",
                Value::CharArray(runmat_value::CharArray::new_row("uicheckbox")),
            ),
            ("Value", Value::Bool(false)),
            ("ValueChangedFcn", Value::Tensor(Tensor::zeros(vec![0, 0]))),
            (
                "Position",
                Value::Tensor(Tensor::new(vec![100.0, 100.0, 84.0, 22.0], vec![1, 4]).unwrap()),
            ),
        ] {
            assert_eq!(
                read(Some(&runtime), &default_check_box, Some(property), "test").unwrap(),
                expected
            );
        }

        let check_box = futures::executor::block_on(create_check_box(
            &runtime,
            FunctionArgumentView::from_slice(&[
                Value::from("Parent"),
                parent.value().clone(),
                Value::from("ValueChangedFcn"),
                Value::from("42"),
            ]),
        ))
        .unwrap();
        let check_box_selection = selected(check_box.value());
        assert_eq!(check_box_selection.figure_handle(), current.figure_handle());
        let executions_before_check_box = executions.get();
        futures::executor::block_on(
            crate::builtins::plotting::properties::set_receiver_properties_with_runtime(
                Some(&runtime),
                check_box.value(),
                FunctionArgumentView::from_slice(&[Value::from("Value"), Value::Num(1.0)]),
                "set",
            ),
        )
        .unwrap()
        .unwrap();
        assert_eq!(executions.get(), executions_before_check_box);
        let checked = selected(check_box.value());
        assert_eq!(
            read(Some(&runtime), &checked, Some("Value"), "test").unwrap(),
            Value::Bool(true)
        );
        let mut uncheck_wait = wait(&[
            check_box.value().clone(),
            Value::from("Value"),
            Value::Bool(false),
        ]);
        assert!(poll_wait(uncheck_wait.as_mut()).is_pending());
        let GraphicsReceiverKind::AppControl { slot, .. } = checked.receiver().kind() else {
            panic!("expected a live check box");
        };
        let checked_scene = {
            let guard = registry();
            checked.validate(&guard).unwrap().scene_lease.clone()
        };
        host.pending_frame.set(true);
        let mut ticket = request_activation(checked.figure_receiver(), &checked_scene, slot)
            .unwrap()
            .unwrap();
        let mut drain = std::pin::pin!(queue.process());
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(drain.as_mut().poll(&mut cx).is_pending());
        assert!(Pin::new(&mut ticket).poll(&mut cx).is_pending());
        host.pending_frame.set(false);
        futures::executor::block_on(drain).unwrap();
        assert_eq!(
            futures::executor::block_on(ticket),
            Ok(GraphicsCallbackResult::Completed)
        );
        assert_eq!(executions.get(), executions_before_check_box + 1);
        let unchecked = selected(check_box.value());
        assert_eq!(
            read(Some(&runtime), &unchecked, Some("Value"), "test").unwrap(),
            Value::Bool(false)
        );
        assert!(matches!(
            poll_wait(uncheck_wait.as_mut()),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        assert!(request_activation(unchecked.figure_receiver(), &checked_scene, slot).is_err());

        let ordinary = Value::Num(
            crate::builtins::plotting::figure::figure_builtin(
                Some(runtime.clone()),
                crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
            )
            .unwrap(),
        );
        let ordinary_handle = current_figure_handle();
        // These controls reuse the same push-button paint kind. Only their
        // issued class controls property Type, nominal class and discovery.
        let modern = futures::executor::block_on(create_button(
            &runtime,
            FunctionArgumentView::from_slice(std::slice::from_ref(&ordinary)),
        ))
        .unwrap();
        let make_classic = |args: &[Value]| {
            futures::executor::block_on(create_classic_control(
                &runtime,
                FunctionArgumentView::from_slice(args),
            ))
        };
        let classic = make_classic(std::slice::from_ref(&ordinary)).unwrap();
        for (value, class, kind) in [
            (
                modern.value(),
                runmat_types::standard::UI_PUSH_BUTTON,
                "uibutton",
            ),
            (
                classic.value(),
                runmat_types::standard::UI_CONTROL,
                "uicontrol",
            ),
        ] {
            let control = selected(value);
            assert_eq!(
                graphics_receiver::graphics_receiver_class(control.receiver()),
                Some(class)
            );
            let ancestor = find_ancestor(
                &runtime,
                &control,
                true,
                |candidate| candidate == class,
                false,
                "test",
            )
            .unwrap()
            .expect("the search starts at the exact live control");
            assert!(ancestor.shares_lease(control.receiver()));
            assert_eq!(
                read(Some(&runtime), &control, Some("Type"), "test").unwrap(),
                Value::CharArray(runmat_value::CharArray::new_row(kind))
            );
            let parent =
                graphics_receiver::graphics_receiver_object(control.figure_receiver().clone())
                    .unwrap()
                    .unwrap();
            assert_eq!(
                crate::builtins::plotting::findobj::findobj_builtin(vec![
                    parent.clone(),
                    Value::string("tYpE"),
                    Value::string(kind.to_ascii_uppercase()),
                ])
                .unwrap(),
                *value
            );
            let found =
                crate::builtins::plotting::findobj::findobj_builtin(vec![parent.clone()]).unwrap();
            let Value::ObjectArray(subtree) = found else {
                panic!("expected the figure and its control")
            };
            assert_eq!(subtree.data().first(), Some(&parent));
            assert_eq!(
                subtree.data().iter().filter(|item| *item == value).count(),
                1
            );
        }
        for value in [modern.value(), classic.value()] {
            assert!(futures::executor::block_on(try_delete(Some(&runtime), value)).unwrap());
        }
        let ordinary_receiver = figure_graphics_receiver(ordinary_handle).unwrap().unwrap();
        let char_row = |text: &str| Value::CharArray(runmat_value::CharArray::new_row(text));
        let cells = Value::Cell(
            runmat_value::CellArray::new(
                vec![char_row("First\ncontinued"), char_row("Second")],
                1,
                2,
            )
            .unwrap(),
        );
        let strings = Value::StringArray(
            StringArray::new(vec!["One".into(), "Two".into()], vec![1, 2]).unwrap(),
        );
        let categorical =
            crate::builtins::table::categorical_from_args(FunctionArgumentView::from_slice(&[
                Value::StringArray(
                    StringArray::new(vec!["Zulu".into(), "Alpha".into()], vec![1, 2]).unwrap(),
                ),
            ]))
            .unwrap();
        let painted = |control: &Value, expected: &str| {
            let selection = selected(control);
            let guard = registry();
            let state = selection.validate(&guard).unwrap();
            let slot = owned_slot(&runtime, &selection, state, "test").unwrap();
            let frame = state
                .figure
                .app_control_frames()
                .iter()
                .find(|frame| frame.slot == slot)
                .unwrap();
            assert_eq!(frame.text, expected);
        };
        for (style, value) in [
            ("pushbutton", None),
            ("togglebutton", Some(1.0)),
            ("checkbox", Some(1.0)),
            ("text", None),
        ] {
            let (typed, display) = match style {
                "pushbutton" => (&cells, "First\ncontinued"),
                "togglebutton" => (&categorical, "Zulu"),
                "checkbox" => (&strings, "One\nTwo"),
                "text" => (&cells, "First\ncontinued\nSecond"),
                _ => unreachable!(),
            };
            let string = if style == "text" {
                typed.clone()
            } else {
                Value::string("Calibrate")
            };
            let mut properties = vec![
                Value::from("String"),
                string.clone(),
                Value::from("Style"),
                Value::from(style),
            ];
            if let Some(value) = value {
                properties.extend([Value::from("Value"), Value::Num(value)]);
            }
            let control = make_classic(&properties).unwrap();
            let receiver = selected(control.value());
            assert!(receiver.figure_receiver().shares_lease(&ordinary_receiver));
            let property = |name| read(Some(&runtime), &receiver, Some(name), "test").unwrap();
            assert_eq!(
                property("Style"),
                Value::CharArray(runmat_value::CharArray::new_row(style))
            );
            assert_eq!(property("String"), string);
            assert_eq!(
                property("Position"),
                Value::Tensor(Tensor::new(vec![20.0, 20.0, 60.0, 20.0], vec![1, 4]).unwrap())
            );
            if let Some(value) = value {
                assert_eq!(property("Value"), Value::Num(value));
            }
            if style != "text" {
                futures::executor::block_on(set(
                    Some(&runtime),
                    &receiver,
                    FunctionArgumentView::from_slice(&[Value::from("String"), typed.clone()]),
                    "test",
                ))
                .unwrap();
            }
            assert_eq!(
                read(
                    Some(&runtime),
                    &selected(control.value()),
                    Some("String"),
                    "test"
                )
                .unwrap(),
                *typed
            );
            painted(control.value(), display);
            assert!(
                futures::executor::block_on(try_delete(Some(&runtime), control.value())).unwrap()
            );
        }
        // Classic slider, list box and pop-up menu (R2026a uicontrol page).
        // 'frame' is not a documented R2026a Style.
        assert!(
            make_classic(&[ordinary.clone(), Value::from("Style"), Value::from("frame")]).is_err()
        );
        let row = |values: &[f64]| {
            Value::Tensor(Tensor::new(values.to_vec(), vec![1, values.len()]).unwrap())
        };
        let property = |control: &Value, name| {
            read(Some(&runtime), &selected(control), Some(name), "test").unwrap()
        };
        let assign = |control: &Value, name, value: Value| {
            futures::executor::block_on(set(
                Some(&runtime),
                &selected(control),
                FunctionArgumentView::from_slice(&[Value::from(name), value]),
                "test",
            ))
        };
        let choice_state = |control: &Value| {
            let selection = selected(control);
            let guard = registry();
            let state = selection.validate(&guard).unwrap();
            let slot = owned_slot(&runtime, &selection, state, "test").unwrap();
            let frame = state
                .figure
                .app_control_frames()
                .iter()
                .find(|frame| frame.slot == slot)
                .unwrap();
            (frame.kind, frame.choice.clone().unwrap())
        };
        let gesture = |control: &Value, choice| {
            let selection = selected(control);
            let GraphicsReceiverKind::AppControl { slot, .. } = selection.receiver().kind() else {
                panic!("expected a live control");
            };
            let scene = {
                let guard = registry();
                selection.validate(&guard).unwrap().scene_lease.clone()
            };
            let ticket = activation::request_choice_activation(
                selection.figure_receiver(),
                &scene,
                slot,
                choice,
            )?
            .expect("a classic choice control accepts gestures");
            futures::executor::block_on(queue.process()).unwrap();
            futures::executor::block_on(ticket).map_err(|_| failure("test", "gesture failed"))
        };
        let renders = |control: &Value| {
            let (kind, state) = choice_state(control);
            state.renderable(kind)
        };
        use runmat_value::GraphicsAppControlChoice as Choice;

        // Style after creation (R2026a UIControl properties: Style). String,
        // Value and Callback stay with the control; the Callback runs under
        // the new style's gesture, and the edit text owner follows 'edit'.
        {
            let click = |control: &Value| {
                let selection = selected(control);
                let GraphicsReceiverKind::AppControl { slot, .. } = selection.receiver().kind()
                else {
                    panic!("expected a live control");
                };
                let scene = {
                    let guard = registry();
                    selection.validate(&guard).unwrap().scene_lease.clone()
                };
                let ticket =
                    activation::request_activation(selection.figure_receiver(), &scene, slot)
                        .unwrap()?;
                futures::executor::block_on(queue.process()).unwrap();
                Some(futures::executor::block_on(ticket).is_ok())
            };
            let edit_state = |control: &Value| {
                let selection = selected(control);
                let guard = registry();
                let state = selection.validate(&guard).unwrap();
                let slot = owned_slot(&runtime, &selection, state, "test").unwrap();
                state.app_controls[&slot].properties.edit_field.is_some()
            };
            let restyle = |control: &Value, pairs: &[Value]| {
                futures::executor::block_on(set(
                    Some(&runtime),
                    &selected(control),
                    FunctionArgumentView::from_slice(pairs),
                    "test",
                ))
            };
            let control = make_classic(&[
                ordinary.clone(),
                Value::from("String"),
                Value::from("Go"),
                Value::from("Callback"),
                Value::from("42"),
            ])
            .unwrap();
            let c = control.value();
            let before = executions.get();
            assert_eq!(click(c), Some(true));
            assert_eq!(executions.get(), before + 1, "push Callback ran");

            restyle(c, &[Value::from("Style"), Value::from("checkbox")]).unwrap();
            assert_eq!(property(c, "Style"), char_row("checkbox"));
            assert_eq!(property(c, "String"), Value::from("Go"));
            assert_eq!(property(c, "Callback"), Value::from("42"));
            assert_eq!(property(c, "Value"), Value::Num(0.0));
            assert_eq!(click(c), Some(true));
            assert_eq!(property(c, "Value"), Value::Num(1.0), "a click checks it");
            assert_eq!(executions.get(), before + 2, "checkbox Callback ran");

            // The checked Value (Max) moves into the slider.
            restyle(c, &[Value::from("Style"), Value::from("slider")]).unwrap();
            assert_eq!(property(c, "Value"), Value::Num(1.0));
            assert!(renders(c));
            gesture(
                c,
                Choice::SliderStep {
                    increase: false,
                    major: true,
                },
            )
            .unwrap();
            assert_eq!(property(c, "Value"), Value::Num(0.9));
            assert_eq!(executions.get(), before + 3, "slider Callback ran");
            assign(c, "SliderStep", row(&[0.02, 0.2])).unwrap();

            // A String in the same call fills the pop-up menu; Value 0.9 is
            // no index, so the menu waits for one, as MATLAB does.
            restyle(
                c,
                &[
                    Value::from("Style"),
                    Value::from("popupmenu"),
                    Value::from("String"),
                    char_row("Red|Green"),
                ],
            )
            .unwrap();
            assert_eq!(property(c, "String"), char_row("Red|Green"));
            assert!(!renders(c));
            assign(c, "Value", Value::Num(2.0)).unwrap();
            assert!(renders(c));
            gesture(
                c,
                Choice::Item {
                    index: 0,
                    toggle: false,
                    extend: false,
                },
            )
            .unwrap();
            assert_eq!(property(c, "Value"), row(&[1.0]));
            assert_eq!(executions.get(), before + 4, "pop-up Callback ran");
            // SliderStep stayed with the control through the list style.
            restyle(c, &[Value::from("Style"), Value::from("slider")]).unwrap();
            assert_eq!(property(c, "SliderStep"), row(&[0.02, 0.2]));
            assert_eq!(property(c, "Value"), Value::Num(1.0));

            // 'edit' creates the edit text state; leaving it retires it.
            assert!(!edit_state(c));
            restyle(
                c,
                &[
                    Value::from("Style"),
                    Value::from("edit"),
                    Value::from("String"),
                    Value::from("typed"),
                ],
            )
            .unwrap();
            assert!(edit_state(c));
            assert_eq!(property(c, "String"), Value::from("typed"));
            assert_eq!(property(c, "Callback"), Value::from("42"));
            assert_eq!(click(c), None, "an edit control takes no press");
            restyle(c, &[Value::from("Style"), Value::from("pushbutton")]).unwrap();
            assert!(!edit_state(c));
            assert_eq!(click(c), Some(true));
            assert_eq!(executions.get(), before + 5, "push Callback ran again");

            // A text control keeps its Callback with no queue role (R2026a
            // UIControl Callback); it never runs.
            restyle(c, &[Value::from("Style"), Value::from("text")]).unwrap();
            assert_eq!(property(c, "Callback"), Value::from("42"));
            assert_eq!(click(c), None);
            assign(c, "Callback", Value::from("")).unwrap();
            assert_eq!(property(c, "Callback"), char_row(""));
            assign(c, "Callback", Value::from("42")).unwrap();
            assert_eq!(property(c, "Callback"), Value::from("42"));
            assert_eq!(click(c), None);
            assert_eq!(executions.get(), before + 5, "a text Callback never runs");
            // Value 1 (Max) stayed with the control: the toggle starts down,
            // and the held Callback is registered under the toggle's role.
            restyle(c, &[Value::from("Style"), Value::from("togglebutton")]).unwrap();
            assert_eq!(property(c, "Value"), Value::Num(1.0));
            assert_eq!(property(c, "Callback"), Value::from("42"));
            assert_eq!(click(c), Some(true));
            assert_eq!(property(c, "Value"), Value::Num(0.0));
            assert_eq!(executions.get(), before + 6, "toggle Callback ran");

            // Enable 'inactive' (R2026a UIControl Enable): the frame paints
            // enabled, takes no input, and the press runs nothing.
            assign(c, "Enable", Value::from("inactive")).unwrap();
            assert_eq!(property(c, "Enable"), char_row("inactive"));
            {
                let selection = selected(c);
                let guard = registry();
                let state = selection.validate(&guard).unwrap();
                let slot = owned_slot(&runtime, &selection, state, "test").unwrap();
                let frame = state
                    .figure
                    .app_control_frames()
                    .iter()
                    .find(|frame| frame.slot == slot)
                    .unwrap();
                assert!(frame.enabled && frame.classic_input.inactive && !frame.takes_input());
            }
            assert_ne!(click(c), Some(true));
            assert_eq!(
                executions.get(),
                before + 6,
                "an inactive control runs nothing"
            );
            assign(c, "Enable", Value::from("on")).unwrap();
            assert_eq!(property(c, "Enable"), Value::Bool(true));
            assert_eq!(click(c), Some(true));
            assert_eq!(executions.get(), before + 7);

            // A failed change leaves the control as it was.
            assert!(restyle(c, &[Value::from("Style"), Value::from("frame")]).is_err());
            assert!(restyle(
                c,
                &[
                    Value::from("Style"),
                    Value::from("edit"),
                    Value::from("Callback"),
                    Value::from("1"),
                ],
            )
            .is_err());
            assert_eq!(property(c, "Style"), char_row("togglebutton"));
            assert!(futures::executor::block_on(try_delete(Some(&runtime), c)).unwrap());
        }

        // Classic properties without a Style of their own (R2026a UIControl
        // properties page): Units, FontUnits, Extent, TooltipString, colors,
        // Children, callback policy, HitTest, selection and the pointer and
        // key callbacks.
        {
            let frame_of = |control: &Value| {
                let selection = selected(control);
                let guard = registry();
                let state = selection.validate(&guard).unwrap();
                let slot = owned_slot(&runtime, &selection, state, "test").unwrap();
                state
                    .figure
                    .app_control_frames()
                    .iter()
                    .find(|frame| frame.slot == slot)
                    .unwrap()
                    .clone()
            };
            let button = make_classic(&[
                ordinary.clone(),
                Value::from("String"),
                Value::from("Go"),
                Value::from("ButtonDownFcn"),
                Value::from("42"),
                Value::from("Position"),
                row(&[10.0, 20.0, 96.0, 48.0]),
            ])
            .unwrap();
            let c = button.value();
            assert!(frame_of(c).classic_input.button_down);
            assert_eq!(property(c, "ButtonDownFcn"), Value::from("42"));
            assert_eq!(property(c, "Units"), char_row("pixels"));
            assign(c, "Units", Value::from("inches")).unwrap();
            assert_eq!(
                property(c, "Position"),
                row(&[10.0 / 96.0, 20.0 / 96.0, 1.0, 0.5])
            );
            assign(c, "Position", row(&[1.0, 1.0, 2.0, 0.5])).unwrap();
            assert_eq!(frame_of(c).position, [96.0, 96.0, 192.0, 48.0]);
            assign(c, "Units", Value::from("normalized")).unwrap();
            let Value::Tensor(normalized) = property(c, "Position") else {
                panic!("normalized Position is numeric");
            };
            assert!(
                normalized.as_f64_slice().unwrap()[2] > 0.0
                    && normalized.as_f64_slice().unwrap()[2] < 1.0
            );
            // Normalized Units: the host resolves the fraction at paint time,
            // and Position reads back exactly as set.
            assert!(frame_of(c).normalized_position.is_some());
            assign(c, "Position", row(&[0.25, 0.5, 0.5, 0.25])).unwrap();
            assert_eq!(
                frame_of(c).normalized_position,
                Some([0.25, 0.5, 0.5, 0.25])
            );
            assert_eq!(property(c, "Position"), row(&[0.25, 0.5, 0.5, 0.25]));
            assign(c, "Units", Value::from("pixels")).unwrap();
            assert_eq!(frame_of(c).normalized_position, None);
            // A classic Figure's panel starts normalized at [0 0 1 1] and
            // keeps fractions outside [0 1]; Scrollable reaches the host.
            let panel = futures::executor::block_on(create_panel(
                &runtime,
                FunctionArgumentView::from_slice(std::slice::from_ref(&ordinary)),
            ))
            .unwrap();
            let p = panel.value();
            assert_eq!(frame_of(p).normalized_position, Some([0.0, 0.0, 1.0, 1.0]));
            assign(p, "Position", row(&[-0.5, 0.25, 2.0, 0.5])).unwrap();
            assert_eq!(property(p, "Position"), row(&[-0.5, 0.25, 2.0, 0.5]));
            assert_eq!(
                frame_of(p).normalized_position,
                Some([-0.5, 0.25, 2.0, 0.5])
            );
            assign(p, "Scrollable", Value::from("on")).unwrap();
            assert!(frame_of(p).scrollable);
            assert_eq!(property(p, "Scrollable"), Value::Bool(true));
            // A child's normalized Position refers to the panel's content box.
            assign(p, "Units", Value::from("pixels")).unwrap();
            assert_eq!(frame_of(p).normalized_position, None);
            let Value::Tensor(inner_pixels) = property(p, "InnerPosition") else {
                panic!("InnerPosition is numeric");
            };
            let child = make_classic(&[
                p.clone(),
                Value::from("Units"),
                Value::from("normalized"),
                Value::from("Position"),
                row(&[0.0, 0.0, 1.0, 1.0]),
            ])
            .unwrap();
            let size = &inner_pixels.as_f64_slice().unwrap()[2..4];
            assert_eq!(frame_of(child.value()).position[2..4], *size);
            assign(c, "Units", Value::from("pixels")).unwrap();
            assign(c, "OuterPosition", row(&[10.0, 20.0, 96.0, 48.0])).unwrap();
            assert_eq!(property(c, "InnerPosition"), row(&[10.0, 20.0, 96.0, 48.0]));
            assign(c, "FontSize", Value::Num(12.0)).unwrap();
            assign(c, "FontUnits", Value::from("pixels")).unwrap();
            assert_eq!(property(c, "FontSize"), Value::Num(16.0));
            assign(c, "FontSize", Value::Num(20.0)).unwrap();
            assert_eq!(frame_of(c).points, 15.0);
            assign(c, "FontUnits", Value::from("points")).unwrap();
            let Value::Tensor(short) = property(c, "Extent") else {
                panic!("Extent is numeric");
            };
            assign(c, "String", Value::from("Go further")).unwrap();
            let Value::Tensor(long) = property(c, "Extent") else {
                panic!("Extent is numeric");
            };
            assert_eq!(
                (
                    short.as_f64_slice().unwrap()[0],
                    short.as_f64_slice().unwrap()[1]
                ),
                (0.0, 0.0)
            );
            assert!(
                long.as_f64_slice().unwrap()[2] > short.as_f64_slice().unwrap()[2]
                    && short.as_f64_slice().unwrap()[2] > 10.0
            );
            assert_eq!(
                long.as_f64_slice().unwrap()[3],
                short.as_f64_slice().unwrap()[3]
            );
            assert!(assign(c, "Extent", row(&[0.0, 0.0, 1.0, 1.0])).is_err());
            assign(c, "TooltipString", Value::from("Run it")).unwrap();
            assert_eq!(property(c, "Tooltip"), Value::from("Run it"));
            assert_eq!(property(c, "TooltipString"), Value::from("Run it"));
            assert_eq!(frame_of(c).tooltip, "Run it");
            let background = property(c, "BackgroundColor");
            assign(c, "BackgroundColor", background.clone()).unwrap();
            assert_eq!(property(c, "BackgroundColor"), background);
            assign(c, "ForegroundColor", row(&[1.0, 0.0, 0.0])).unwrap();
            assert_eq!(property(c, "ForegroundColor"), row(&[1.0, 0.0, 0.0]));
            assert_eq!(frame_of(c).font_color, Some([1.0, 0.0, 0.0]));
            assert_eq!(
                property(c, "Children"),
                Value::Tensor(Tensor::zeros(vec![0, 0]))
            );
            assign(c, "Children", Value::Tensor(Tensor::zeros(vec![0, 0]))).unwrap();
            assert!(assign(c, "Children", Value::Num(1.0)).is_err());
            assert_eq!(property(c, "CreateFcn"), char_row(""));
            assert_eq!(property(c, "DeleteFcn"), char_row(""));
            assert_eq!(property(c, "BeingDeleted"), Value::Bool(false));
            assert_eq!(property(c, "Interruptible"), Value::Bool(true));
            assert_eq!(property(c, "BusyAction"), char_row("queue"));
            assign(c, "BusyAction", Value::from("cancel")).unwrap();
            assign(c, "Interruptible", Value::from("off")).unwrap();
            assert_eq!(property(c, "BusyAction"), char_row("cancel"));
            assert_eq!(property(c, "Interruptible"), Value::Bool(false));
            assert_eq!(property(c, "Selected"), Value::Bool(false));
            assign(c, "Selected", Value::from("on")).unwrap();
            assert!(frame_of(c).classic_input.highlighted);
            assign(c, "SelectionHighlight", Value::from("off")).unwrap();
            assert!(!frame_of(c).classic_input.highlighted);
            let before = executions.get();
            gesture(c, Choice::ButtonDown).unwrap();
            assert_eq!(executions.get(), before + 1, "ButtonDownFcn ran");
            assign(c, "HitTest", Value::from("off")).unwrap();
            assert!(frame_of(c).classic_input.hit_test_off);
            {
                let selection = selected(c);
                let GraphicsReceiverKind::AppControl { slot, .. } = selection.receiver().kind()
                else {
                    panic!("expected a live control");
                };
                let scene = {
                    let guard = registry();
                    selection.validate(&guard).unwrap().scene_lease.clone()
                };
                assert!(
                    activation::request_choice_activation(
                        selection.figure_receiver(),
                        &scene,
                        slot,
                        Choice::ButtonDown,
                    )
                    .unwrap()
                    .is_none(),
                    "HitTest off: a press never selects the control"
                );
            }
            assign(c, "HitTest", Value::from("on")).unwrap();
            let key = runmat_value::GraphicsAppControlKey {
                key: "a",
                character: Some('a'),
                shift: false,
                control: false,
                alt: false,
                command: false,
            };
            assign(c, "KeyPressFcn", Value::from("42")).unwrap();
            assign(c, "KeyReleaseFcn", Value::from("42")).unwrap();
            assert!(frame_of(c).classic_input.key_press);
            let before = executions.get();
            gesture(
                c,
                Choice::Key {
                    released: false,
                    key,
                },
            )
            .unwrap();
            gesture(
                c,
                Choice::Key {
                    released: true,
                    key,
                },
            )
            .unwrap();
            assert_eq!(
                executions.get(),
                before + 2,
                "KeyPressFcn and KeyReleaseFcn ran"
            );
            assign(c, "KeyPressFcn", Value::from("")).unwrap();
            assert!(!frame_of(c).classic_input.key_press);
            assert_eq!(property(c, "KeyPressFcn"), char_row(""));
            // Parent is settable: into a uipanel of the same ordinary
            // Figure (R2026a uipanel: a Figure created with figure is a
            // valid parent), and back to the Figure.
            let figure_object = property(c, "Parent");
            assign(c, "Parent", figure_object.clone()).unwrap();
            assert_eq!(frame_of(c).parent_slot, None);
            let panel = futures::executor::block_on(create_panel(
                &runtime,
                FunctionArgumentView::from_slice(&[
                    ordinary.clone(),
                    Value::from("Title"),
                    Value::from("Options"),
                    Value::from("Units"),
                    Value::from("pixels"),
                    Value::from("Position"),
                    row(&[10.0, 10.0, 200.0, 120.0]),
                ]),
            ))
            .unwrap();
            let panel_slot = match selected(panel.value()).receiver().kind() {
                GraphicsReceiverKind::AppControl { slot, .. } => slot,
                _ => panic!("expected a live panel"),
            };
            assert!(selected(panel.value())
                .figure_receiver()
                .shares_lease(selected(c).figure_receiver()));
            assign(c, "Parent", panel.value().clone()).unwrap();
            assert_eq!(frame_of(c).parent_slot, Some(panel_slot));
            assert_eq!(property(c, "Parent"), *panel.value());
            assert_eq!(executions.get(), before + 2, "moving runs no callback");
            // Panel ButtonDownFcn, SizeChangedFcn and ResizeFcn are registered
            // actions: a body press and a presented size change run them.
            let p = panel.value();
            assert!(!frame_of(p).classic_input.button_down);
            assign(p, "ButtonDownFcn", Value::from("42")).unwrap();
            assign(p, "ResizeFcn", Value::from("42")).unwrap();
            assert!(frame_of(p).classic_input.button_down);
            assert!(frame_of(p).classic_input.size_changed);
            assert_eq!(property(p, "ButtonDownFcn"), Value::from("42"));
            assert_eq!(property(p, "ResizeFcn"), Value::from("42"));
            assert_eq!(property(p, "SizeChangedFcn"), char_row(""));
            assert!(assign(p, "KeyPressFcn", Value::from("42")).is_err());
            assert!(assign(c, "SizeChangedFcn", Value::from("42")).is_err());
            gesture(p, Choice::ButtonDown).unwrap();
            assert_eq!(executions.get(), before + 3, "panel ButtonDownFcn ran");
            let size = |width: f64| Choice::SizeChanged {
                width,
                height: 120.0,
            };
            gesture(p, size(200.0)).unwrap();
            assert_eq!(executions.get(), before + 4, "ResizeFcn ran alone");
            assign(p, "SizeChangedFcn", Value::from("42")).unwrap();
            {
                // The callback's own successor scene reports the same size.
                let selection = selected(p);
                let GraphicsReceiverKind::AppControl { slot, .. } = selection.receiver().kind()
                else {
                    panic!("expected a live panel");
                };
                let scene = {
                    let guard = registry();
                    selection.validate(&guard).unwrap().scene_lease.clone()
                };
                assert!(activation::request_choice_activation(
                    selection.figure_receiver(),
                    &scene,
                    slot,
                    size(200.0),
                )
                .unwrap()
                .is_none());
            }
            gesture(p, size(240.0)).unwrap();
            assert_eq!(
                executions.get(),
                before + 5,
                "SizeChangedFcn ran in its place"
            );
            for callback in ["ButtonDownFcn", "ResizeFcn", "SizeChangedFcn"] {
                assign(p, callback, Value::from("")).unwrap();
            }
            assert!(!frame_of(p).classic_input.button_down);
            assert!(!frame_of(p).classic_input.size_changed);
            // Normalized Units now measure against the panel's content box
            // (inside the border and below the title), where hosts place it.
            assign(c, "Units", Value::from("normalized")).unwrap();
            assign(c, "Position", row(&[0.5, 0.5, 0.25, 0.25])).unwrap();
            let Value::Tensor(inner) = property(p, "InnerPosition") else {
                panic!("InnerPosition is numeric");
            };
            let [width, height] = [
                inner.as_f64_slice().unwrap()[2],
                inner.as_f64_slice().unwrap()[3],
            ];
            assert_eq!(
                frame_of(c).position,
                [0.5 * width, 0.5 * height, 0.25 * width, 0.25 * height]
            );
            assert_eq!(
                frame_of(c).normalized_position,
                Some([0.5, 0.5, 0.25, 0.25])
            );
            assign(c, "Units", Value::from("pixels")).unwrap();
            // A classic control can also be created in the panel.
            let inner = make_classic(&[
                panel.value().clone(),
                Value::from("Style"),
                Value::from("checkbox"),
            ])
            .unwrap();
            assert_eq!(frame_of(inner.value()).parent_slot, Some(panel_slot));
            assign(c, "Parent", figure_object.clone()).unwrap();
            assert_eq!(frame_of(c).parent_slot, None);
            assert!(
                futures::executor::block_on(try_delete(Some(&runtime), panel.value())).unwrap()
            );
            assert!(
                futures::executor::block_on(try_delete(Some(&runtime), inner.value())).is_err(),
                "deleting the panel deleted its child"
            );
            assert_eq!(
                property(c, "CData"),
                Value::Tensor(Tensor::zeros(vec![0, 0]))
            );
            let image = Value::Tensor(Tensor::new(vec![0.5; 4 * 6 * 3], vec![4, 6, 3]).unwrap());
            assign(c, "CData", image.clone()).unwrap();
            assert_eq!(property(c, "CData"), image);
            assert!(
                frame_of(c).icon.is_some(),
                "CData is painted on the button face"
            );
            assert!(assign(c, "CData", row(&[1.0, 2.0])).is_err());
            assert!(futures::executor::block_on(try_delete(Some(&runtime), c)).unwrap());
        }

        let slider = make_classic(&[
            ordinary.clone(),
            Value::from("Style"),
            Value::from("slider"),
            Value::from("Value"),
            Value::Num(0.5),
            Value::from("Min"),
            Value::Num(-2.0),
            Value::from("Max"),
            Value::Num(2.0),
            Value::from("SliderStep"),
            row(&[0.05, 0.25]),
        ])
        .unwrap();
        assert_eq!(property(slider.value(), "Style"), char_row("slider"));
        assert_eq!(property(slider.value(), "Value"), Value::Num(0.5));
        assert_eq!(property(slider.value(), "Min"), Value::Num(-2.0));
        assert_eq!(property(slider.value(), "SliderStep"), row(&[0.05, 0.25]));
        assert!(assign(slider.value(), "SliderStep", row(&[0.5, 0.1])).is_err());
        assert!(assign(slider.value(), "SliderStep", row(&[0.0, 0.1])).is_err());
        assert!(assign(slider.value(), "SliderStep", Value::Num(0.1)).is_err());
        // uicontrol('Style','slider') with no parent goes to the current
        // figure and takes the R2026a defaults: Value 0, Min 0, Max 1,
        // SliderStep [0.01 0.1].
        let bare = make_classic(&[Value::from("Style"), Value::from("slider")])
            .expect("uicontrol('Style','slider') constructs");
        assert_eq!(property(bare.value(), "Style"), char_row("slider"));
        assert_eq!(property(bare.value(), "Value"), Value::Num(0.0));
        assert_eq!(property(bare.value(), "Min"), Value::Num(0.0));
        assert_eq!(property(bare.value(), "Max"), Value::Num(1.0));
        assert_eq!(property(bare.value(), "SliderStep"), row(&[0.01, 0.1]));
        assign(bare.value(), "Value", Value::Num(0.75)).unwrap();
        assert_eq!(property(bare.value(), "Value"), Value::Num(0.75));
        assign(bare.value(), "Max", Value::Num(10.0)).unwrap();
        assert_eq!(property(bare.value(), "Max"), Value::Num(10.0));
        assert!(futures::executor::block_on(try_delete(Some(&runtime), bare.value())).unwrap());
        assert!(renders(slider.value()));
        // A Value outside Min..Max is kept and the slider is not drawn.
        assign(slider.value(), "Value", Value::Num(5.0)).unwrap();
        assert_eq!(property(slider.value(), "Value"), Value::Num(5.0));
        assert!(!renders(slider.value()));
        // A gesture from a frame drawn before the change is stale: dropped,
        // with no change and no Callback.
        gesture(slider.value(), Choice::SliderFraction(0.5)).unwrap();
        assert_eq!(property(slider.value(), "Value"), Value::Num(5.0));
        assign(slider.value(), "Value", Value::Num(0.5)).unwrap();
        // A trough click moves one major step: 0.25 * (Max - Min).
        gesture(
            slider.value(),
            Choice::SliderStep {
                increase: true,
                major: true,
            },
        )
        .unwrap();
        assert_eq!(property(slider.value(), "Value"), Value::Num(1.5));
        gesture(
            slider.value(),
            Choice::SliderStep {
                increase: true,
                major: true,
            },
        )
        .unwrap();
        assert_eq!(property(slider.value(), "Value"), Value::Num(2.0));
        gesture(slider.value(), Choice::SliderFraction(0.25)).unwrap();
        assert_eq!(property(slider.value(), "Value"), Value::Num(-1.0));
        gesture(
            slider.value(),
            Choice::SliderStep {
                increase: false,
                major: false,
            },
        )
        .unwrap();
        assert_eq!(property(slider.value(), "Value"), Value::Num(-1.2));
        // Min >= Max is kept; the slider is not drawn until it is valid.
        assign(slider.value(), "Min", Value::Num(3.0)).unwrap();
        assert!(!renders(slider.value()));
        assign(slider.value(), "Min", Value::Num(-2.0)).unwrap();
        assert!(renders(slider.value()));
        assert!(assign(slider.value(), "Value", Value::Num(f64::NAN)).is_err());
        // Every style keeps SliderStep and ListboxTop, as MATLAB does.
        assert_eq!(property(slider.value(), "ListboxTop"), Value::Num(1.0));
        assign(slider.value(), "ListboxTop", Value::Num(3.0)).unwrap();
        assert_eq!(property(slider.value(), "ListboxTop"), Value::Num(3.0));

        let list = make_classic(&[
            ordinary.clone(),
            Value::from("Style"),
            Value::from("listbox"),
            Value::from("String"),
            char_row("Red|Green|Blue|Cyan"),
            Value::from("Max"),
            Value::Num(2.0),
            Value::from("Value"),
            row(&[1.0, 3.0]),
        ])
        .unwrap();
        assert_eq!(property(list.value(), "Style"), char_row("listbox"));
        assert_eq!(
            property(list.value(), "String"),
            char_row("Red|Green|Blue|Cyan")
        );
        painted(list.value(), "Red\nGreen\nBlue\nCyan");
        assert_eq!(property(list.value(), "Value"), row(&[1.0, 3.0]));
        assert_eq!(property(list.value(), "ListboxTop"), Value::Num(1.0));
        assign(list.value(), "ListboxTop", Value::Num(2.7)).unwrap();
        assert_eq!(property(list.value(), "ListboxTop"), Value::Num(2.0));
        assert!(assign(list.value(), "ListboxTop", Value::Num(0.5)).is_err());
        assert!(assign(list.value(), "Value", Value::Num(0.0)).is_err());
        assert!(assign(list.value(), "Value", Value::Num(1.5)).is_err());
        let toggle = |index| Choice::Item {
            index,
            toggle: true,
            extend: false,
        };
        gesture(list.value(), toggle(1)).unwrap();
        assert_eq!(property(list.value(), "Value"), row(&[1.0, 2.0, 3.0]));
        gesture(list.value(), toggle(0)).unwrap();
        assert_eq!(property(list.value(), "Value"), row(&[2.0, 3.0]));
        gesture(
            list.value(),
            Choice::Item {
                index: 3,
                toggle: false,
                extend: true,
            },
        )
        .unwrap();
        assert_eq!(property(list.value(), "Value"), row(&[2.0, 3.0, 4.0]));
        gesture(
            list.value(),
            Choice::Item {
                index: 0,
                toggle: false,
                extend: false,
            },
        )
        .unwrap();
        assert_eq!(property(list.value(), "Value"), row(&[1.0]));
        // A wheel scroll writes ListboxTop and does not run the Callback.
        assign(
            list.value(),
            "Callback",
            char_row("error('appui:wheel', 'ran')"),
        )
        .unwrap();
        gesture(list.value(), Choice::ListTop(2)).unwrap();
        assert_eq!(property(list.value(), "ListboxTop"), Value::Num(3.0));
        assert_eq!(property(list.value(), "Value"), row(&[1.0]));
        gesture(list.value(), Choice::ListTop(9)).unwrap();
        assert_eq!(property(list.value(), "ListboxTop"), Value::Num(3.0));
        assign(list.value(), "Callback", char_row("")).unwrap();
        // Multiple selection needs Max - Min > 1; empty Value then is valid.
        assign(
            list.value(),
            "Value",
            Value::Tensor(Tensor::zeros(vec![0, 0])),
        )
        .unwrap();
        assert!(renders(list.value()));
        assign(list.value(), "Max", Value::Num(1.0)).unwrap();
        assert!(!renders(list.value()));
        assign(list.value(), "Value", Value::Num(2.0)).unwrap();
        assert!(renders(list.value()));
        gesture(list.value(), toggle(0)).unwrap();
        assert_eq!(property(list.value(), "Value"), row(&[1.0]));
        // An index past the items is kept and the list is not drawn.
        assign(list.value(), "Value", Value::Num(9.0)).unwrap();
        assert!(!renders(list.value()));

        let popup = make_classic(&[
            ordinary.clone(),
            Value::from("Style"),
            Value::from("popupmenu"),
            Value::from("String"),
            strings.clone(),
        ])
        .unwrap();
        assert_eq!(property(popup.value(), "Style"), char_row("popupmenu"));
        assert_eq!(property(popup.value(), "Value"), row(&[1.0]));
        assert_eq!(property(popup.value(), "String"), strings);
        painted(popup.value(), "One\nTwo");
        gesture(
            popup.value(),
            Choice::Item {
                index: 1,
                toggle: true,
                extend: false,
            },
        )
        .unwrap();
        assert_eq!(property(popup.value(), "Value"), row(&[2.0]));
        gesture(
            popup.value(),
            Choice::Item {
                index: 5,
                toggle: false,
                extend: false,
            },
        )
        .unwrap();
        assert_eq!(property(popup.value(), "Value"), row(&[2.0]));
        assign(popup.value(), "ListboxTop", Value::Num(2.0)).unwrap();
        assert_eq!(property(popup.value(), "ListboxTop"), Value::Num(2.0));
        assert_eq!(property(popup.value(), "SliderStep"), row(&[0.01, 0.1]));
        // A pop-up list takes no wheel scroll gesture.
        gesture(popup.value(), Choice::ListTop(0)).unwrap();
        assert_eq!(property(popup.value(), "ListboxTop"), Value::Num(2.0));
        assign(popup.value(), "String", char_row("")).unwrap();
        assert!(!renders(popup.value()));
        // A character matrix gives one item per row, without its padding.
        let matrix = make_classic(&[
            ordinary.clone(),
            Value::from("Style"),
            Value::from("popupmenu"),
            Value::from("String"),
            Value::CharArray(
                runmat_value::CharArray::from_unicode_scalars("AlphaBeta ".chars().collect(), 2, 5)
                    .unwrap(),
            ),
        ])
        .unwrap();
        painted(matrix.value(), "Alpha\nBeta");
        // Value, Min, Max, SliderStep and ListboxTop on the other styles.
        for style in ["pushbutton", "text", "edit", "checkbox", "togglebutton"] {
            let control = make_classic(&[
                ordinary.clone(),
                Value::from("Style"),
                Value::from(style),
                Value::from("SliderStep"),
                row(&[0.02, 0.2]),
                Value::from("ListboxTop"),
                Value::Num(3.9),
            ])
            .unwrap();
            assert_eq!(
                property(control.value(), "SliderStep"),
                row(&[0.02, 0.2]),
                "{style}"
            );
            assert_eq!(
                property(control.value(), "ListboxTop"),
                Value::Num(3.0),
                "{style}"
            );
            assert_eq!(property(control.value(), "Min"), Value::Num(0.0), "{style}");
            assert_eq!(property(control.value(), "Max"), Value::Num(1.0), "{style}");
            assert_eq!(
                property(control.value(), "Value"),
                Value::Num(0.0),
                "{style}"
            );
            assert!(assign(control.value(), "SliderStep", row(&[0.3, 0.2])).is_err());
            assert!(assign(control.value(), "ListboxTop", Value::Num(0.0)).is_err());
            assign(control.value(), "SliderStep", row(&[0.1, 0.5])).unwrap();
            assert_eq!(
                property(control.value(), "SliderStep"),
                row(&[0.1, 0.5]),
                "{style}"
            );
            if !matches!(style, "checkbox" | "togglebutton") {
                assign(control.value(), "Value", Value::Num(5.0)).unwrap();
                assert_eq!(
                    property(control.value(), "Value"),
                    Value::Num(5.0),
                    "{style}"
                );
                assign(control.value(), "Max", Value::Num(-1.0)).unwrap();
                assert_eq!(
                    property(control.value(), "Max"),
                    Value::Num(-1.0),
                    "{style}"
                );
            }
            assert!(
                futures::executor::block_on(try_delete(Some(&runtime), control.value())).unwrap()
            );
        }
        assert!(futures::executor::block_on(try_delete(Some(&runtime), matrix.value())).unwrap());
        for control in [slider, list, popup] {
            assert!(
                futures::executor::block_on(try_delete(Some(&runtime), control.value())).unwrap()
            );
        }
        let before_radio_construction = current_figure_revision(ordinary_handle);
        assert!(make_classic(&[
            ordinary.clone(),
            Value::from("Style"),
            Value::from("radiobutton"),
            Value::from("ValueChangedFcn"),
            Value::from("42"),
        ])
        .is_err());
        assert_eq!(
            current_figure_revision(ordinary_handle),
            before_radio_construction
        );
        let radio = make_classic(&[
            ordinary.clone(),
            Value::from("Callback"),
            Value::from("42"),
            Value::from("String"),
            cells.clone(),
            Value::from("Max"),
            Value::Num(7.0),
            Value::from("Style"),
            Value::from("radiobutton"),
            Value::from("Min"),
            Value::Num(-4.0),
            Value::from("ForegroundColor"),
            Value::from("red"),
        ])
        .unwrap();
        let radio_property =
            |name| read(Some(&runtime), &selected(radio.value()), Some(name), "test").unwrap();
        let radio_selection = selected(radio.value());
        assert!(radio_selection
            .figure_receiver()
            .shares_lease(&ordinary_receiver));
        assert_eq!(
            graphics_receiver::graphics_receiver_class(radio_selection.receiver()),
            Some(runmat_types::standard::UI_CONTROL)
        );
        assert_eq!(radio_property("Style"), char_row("radiobutton"));
        assert_eq!(radio_property("String"), cells);
        assert_eq!(radio_property("Min"), Value::Num(-4.0));
        assert_eq!(radio_property("Max"), Value::Num(7.0));
        assert_eq!(radio_property("Value"), Value::Num(-4.0));
        assert_eq!(radio_property("Callback"), Value::from("42"));
        assert_eq!(
            radio_property("ForegroundColor"),
            color(Some([1.0, 0.0, 0.0]), "test").unwrap()
        );
        painted(radio.value(), "First\ncontinued");
        assert!(read(
            Some(&runtime),
            &radio_selection,
            Some("ValueChangedFcn"),
            "test"
        )
        .is_err());
        let set_radio_callback = |property, value: Value| {
            futures::executor::block_on(set(
                Some(&runtime),
                &selected(radio.value()),
                FunctionArgumentView::from_slice(&[Value::from(property), value]),
                "test",
            ))
        };
        let radio_revision = current_figure_revision(ordinary_handle);
        assert!(set_radio_callback("ValueChangedFcn", Value::from("42")).is_err());
        assert_eq!(current_figure_revision(ordinary_handle), radio_revision);
        assert_eq!(radio_property("Callback"), Value::from("42"));
        for classic_callback in [char_row(""), Value::from("42")] {
            set_radio_callback("Callback", classic_callback.clone()).unwrap();
            assert_eq!(radio_property("Callback"), classic_callback);
        }
        let set_radio_value = |value| {
            futures::executor::block_on(set(
                Some(&runtime),
                &selected(radio.value()),
                FunctionArgumentView::from_slice(&[Value::from("Value"), Value::Num(value)]),
                "test",
            ))
        };
        let radio_revision = current_figure_revision(ordinary_handle);
        assert!(set_radio_value(0.0).is_err());
        assert_eq!(current_figure_revision(ordinary_handle), radio_revision);
        let before_radio_input = executions.get();
        set_radio_value(7.0).unwrap();
        assert_eq!(radio_property("Value"), Value::Num(7.0));
        assert_eq!(executions.get(), before_radio_input);
        for (click, endpoint) in [(1, -4.0), (2, 7.0)] {
            let current = selected(radio.value());
            let GraphicsReceiverKind::AppControl { slot, .. } = current.receiver().kind() else {
                panic!("expected a live classic radio control");
            };
            let exact_scene = {
                let guard = registry();
                current.validate(&guard).unwrap().scene_lease.clone()
            };
            let ticket = request_activation(current.figure_receiver(), &exact_scene, slot)
                .unwrap()
                .unwrap();
            futures::executor::block_on(queue.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(ticket),
                Ok(GraphicsCallbackResult::Completed)
            );
            assert_eq!(radio_property("Value"), Value::Num(endpoint));
            assert_eq!(executions.get(), before_radio_input + click);
            assert!(request_activation(current.figure_receiver(), &exact_scene, slot).is_err());
        }
        assert!(futures::executor::block_on(try_delete(Some(&runtime), radio.value())).unwrap());

        let make_radio_group = || {
            futures::executor::block_on(create_button_group(
                &runtime,
                FunctionArgumentView::from_slice(std::slice::from_ref(&ordinary)),
            ))
            .unwrap()
        };
        let group = make_radio_group();
        let read_selected = || {
            read(
                Some(&runtime),
                &selected(group.value()),
                Some("SelectedObject"),
                "test",
            )
            .unwrap()
        };
        assert!(matches!(read_selected(), Value::ObjectArray(value)
            if value.shape() == [0, 0]
                && value.class_name().is(runmat_types::standard::GRAPHICS_PLACEHOLDER)));
        let grouped_radio = |parent: &Value, min, max| {
            make_classic(&[
                parent.clone(),
                Value::from("Style"),
                Value::from("radiobutton"),
                Value::from("Min"),
                Value::Num(min),
                Value::from("Max"),
                Value::Num(max),
            ])
            .unwrap()
        };
        let first = grouped_radio(group.value(), -4.0, 7.0);
        let second = grouped_radio(group.value(), 10.0, 20.0);
        let endpoints = |first_value, second_value| {
            for (radio, expected) in [(first.value(), first_value), (second.value(), second_value)]
            {
                let radio = selected(radio);
                assert_eq!(
                    read(Some(&runtime), &radio, Some("Parent"), "test").unwrap(),
                    *group.value()
                );
                assert_eq!(
                    read(Some(&runtime), &radio, Some("Value"), "test").unwrap(),
                    Value::Num(expected)
                );
            }
        };
        assert_eq!(read_selected(), *first.value());
        endpoints(7.0, 10.0);

        let set_grouped = |receiver: &Value, key: &str, value: Value| {
            futures::executor::block_on(set(
                Some(&runtime),
                &selected(receiver),
                FunctionArgumentView::from_slice(&[Value::from(key), value]),
                "test",
            ))
        };
        let mut first_wait = wait(&[first.value().clone(), Value::from("Value")]);
        let mut second_wait = wait(&[second.value().clone(), Value::from("Value")]);
        assert!(poll_wait(first_wait.as_mut()).is_pending());
        assert!(poll_wait(second_wait.as_mut()).is_pending());
        let before_switch = current_figure_revision(ordinary_handle);
        let before_grouped_callbacks = executions.get();
        host.refuse.set(true);
        assert!(set_grouped(second.value(), "Value", Value::Num(20.0)).is_err());
        host.refuse.set(false);
        assert_eq!(current_figure_revision(ordinary_handle), before_switch);
        assert_eq!(read_selected(), *first.value());
        endpoints(7.0, 10.0);
        assert!(poll_wait(first_wait.as_mut()).is_pending());
        assert!(poll_wait(second_wait.as_mut()).is_pending());

        set_grouped(second.value(), "Value", Value::Num(20.0)).unwrap();
        assert_eq!(read_selected(), *second.value());
        endpoints(-4.0, 20.0);
        assert!(matches!(
            poll_wait(first_wait.as_mut()),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        assert!(matches!(
            poll_wait(second_wait.as_mut()),
            Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
        ));
        let switched = current_figure_revision(ordinary_handle);
        set_grouped(group.value(), "SelectedObject", second.value().clone()).unwrap();
        assert_eq!(current_figure_revision(ordinary_handle), switched);
        set_grouped(group.value(), "SelectedObject", first.value().clone()).unwrap();
        assert_eq!(read_selected(), *first.value());
        endpoints(7.0, 10.0);
        assert_eq!(executions.get(), before_grouped_callbacks);

        let neighboring_group = make_radio_group();
        let neighboring_radio = grouped_radio(neighboring_group.value(), -1.0, 1.0);
        let refused = current_figure_revision(ordinary_handle);
        assert!(set_grouped(first.value(), "Value", Value::Num(-4.0)).is_err());
        assert!(set_grouped(second.value(), "Callback", Value::from("42")).is_err());
        assert!(set_grouped(group.value(), "SelectionChangedFcn", Value::from("42")).is_err());
        assert!(set_grouped(
            group.value(),
            "SelectedObject",
            Value::Tensor(Tensor::zeros(vec![0, 0]))
        )
        .is_err());
        assert!(set_grouped(group.value(), "SelectedObject", check_box.value().clone()).is_err());
        assert!(set_grouped(
            group.value(),
            "SelectedObject",
            neighboring_radio.value().clone()
        )
        .is_err());
        assert!(make_classic(&[
            group.value().clone(),
            Value::from("Style"),
            Value::from("radiobutton"),
            Value::from("Value"),
            Value::Num(1.0),
        ])
        .is_err());
        assert!(futures::executor::block_on(try_delete(Some(&runtime), first.value())).is_err());
        let grouped_current = selected(second.value());
        let GraphicsReceiverKind::AppControl { slot, .. } = grouped_current.receiver().kind()
        else {
            panic!("expected a real grouped radio");
        };
        assert!(request_activation(
            grouped_current.figure_receiver(),
            grouped_current.scene_lease(),
            slot
        )
        .unwrap()
        .is_none());
        assert_eq!(current_figure_revision(ordinary_handle), refused);
        assert_eq!(read_selected(), *first.value());
        assert_eq!(
            read(
                Some(&runtime),
                &selected(neighboring_group.value()),
                Some("SelectedObject"),
                "test"
            )
            .unwrap(),
            *neighboring_radio.value(),
        );
        endpoints(7.0, 10.0);

        assert!(futures::executor::block_on(try_delete(Some(&runtime), second.value())).unwrap());
        let replacement = grouped_radio(group.value(), -5.0, 9.0);
        assert!(set_grouped(group.value(), "SelectedObject", second.value().clone()).is_err());
        assert_eq!(read_selected(), *first.value());
        assert!(futures::executor::block_on(try_delete(Some(&runtime), group.value())).unwrap());
        assert!(
            futures::executor::block_on(try_delete(Some(&runtime), replacement.value())).is_err()
        );
        assert!(
            futures::executor::block_on(try_delete(Some(&runtime), neighboring_group.value()))
                .unwrap()
        );

        let before = current_figure_revision(ordinary_handle).unwrap();
        // 'frame' is not an R2026a Style value.
        assert!(make_classic(&[Value::from("Style"), Value::from("frame")]).is_err());
        assert!(make_classic(&[
            Value::from("Style"),
            Value::from("pushbutton"),
            Value::from("Style"),
            Value::from("text")
        ])
        .is_err());
        assert_eq!(current_figure_revision(ordinary_handle), Some(before));
        // waitfor.html on classic uicontrols: Value is the numeric Min/Max
        // endpoint that get reports, and String is observable. A classic edit
        // has no Value.
        {
            let assign = |control: &Value, name: &str, value: Value| {
                futures::executor::block_on(
                    crate::builtins::plotting::properties::set_receiver_properties_with_runtime(
                        Some(&runtime),
                        control,
                        FunctionArgumentView::from_slice(&[Value::from(name), value]),
                        "set",
                    ),
                )
                .unwrap()
                .unwrap();
            };
            let toggle = make_classic(&[
                Value::from("Style"),
                Value::from("togglebutton"),
                Value::from("Min"),
                Value::Num(-2.0),
                Value::from("Max"),
                Value::Num(7.0),
                Value::from("Value"),
                Value::Num(7.0),
            ])
            .unwrap();
            let toggle = toggle.value().clone();
            let edit = make_classic(&[
                Value::from("Style"),
                Value::from("edit"),
                Value::from("String"),
                Value::from("a"),
            ])
            .unwrap();
            let edit = edit.value().clone();
            assert!(control_wait_satisfied(&mut pending_control_wait(
                &runtime,
                &[toggle.clone(), Value::from("Value"), Value::Num(7.0)],
            )));
            let mut value_equals = pending_control_wait(
                &runtime,
                &[toggle.clone(), Value::from("Value"), Value::Num(-2.0)],
            );
            let mut value_changes =
                pending_control_wait(&runtime, &[toggle.clone(), Value::from("Value")]);
            let mut string_changes =
                pending_control_wait(&runtime, &[toggle.clone(), Value::from("String")]);
            let mut edit_equals = pending_control_wait(
                &runtime,
                &[edit.clone(), Value::from("String"), Value::from("typed")],
            );
            for wait in [
                &mut value_equals,
                &mut value_changes,
                &mut string_changes,
                &mut edit_equals,
            ] {
                assert!(poll_control_wait(wait).is_pending());
            }
            assign(&toggle, "Value", Value::Num(-2.0));
            assert!(control_wait_satisfied(&mut value_equals));
            assert!(control_wait_satisfied(&mut value_changes));
            assign(&toggle, "String", Value::from("Go"));
            assert!(control_wait_satisfied(&mut string_changes));
            assign(&edit, "String", Value::from("typed"));
            assert!(control_wait_satisfied(&mut edit_equals));
            // get has no Value on a classic edit and no Text on a classic
            // control: waitfor.html keeps an invalid name blocked until the
            // control is deleted.
            let mut invalid_names = [
                pending_control_wait(&runtime, &[edit.clone(), Value::from("Value")]),
                pending_control_wait(&runtime, &[toggle.clone(), Value::from("Text")]),
                pending_control_wait(&runtime, &[toggle.clone(), Value::from("NoSuchName")]),
            ];
            assign(&toggle, "String", Value::from("Again"));
            for wait in &mut invalid_names {
                assert!(poll_control_wait(wait).is_pending());
            }
            drop((value_equals, value_changes, string_changes, edit_equals));
            for control in [&toggle, &edit] {
                assert!(futures::executor::block_on(try_delete(Some(&runtime), control)).unwrap());
            }
            for wait in &mut invalid_names {
                assert!(matches!(
                    poll_control_wait(wait),
                    Poll::Ready(Ok(FigureWaitOutcome::Retired))
                ));
            }
        }
        let classic_toggle = make_classic(&[
            Value::from("Value"),
            Value::Num(7.0),
            Value::from("Max"),
            Value::Num(7.0),
            Value::from("Style"),
            Value::from("togglebutton"),
            Value::from("Min"),
            Value::Num(-2.0),
        ])
        .unwrap();
        let focus_args = |value: &Value| {
            crate::call::BuiltinArguments::from_borrowed(
                std::slice::from_ref(value),
                Some(&runtime),
            )
            .unwrap()
        };
        let presenter = runtime.service_ports().graphics_presentation().unwrap();
        let focus = AppControlFocusRequest::prepare(
            &runtime,
            focus_args(classic_toggle.value()),
            presenter,
        )
        .unwrap();
        assert!(focus
            .original_control()
            .shares_lease(selected(classic_toggle.value()).receiver()));
        assert!(focus.check(&runtime).is_ok());
        assert!(focus.check(&successor_invocation).is_err());
        assert!(focus
            .check(&runtime.clone().with_service_ports(
                RuntimeServicePorts::default().with_graphics_presentation(Rc::new(Host::default())),
            ))
            .is_err());
        assert!(
            AppControlFocusRequest::prepare(&runtime, focus_args(&ordinary), presenter).is_err()
        );
        let no_result = futures::executor::block_on(
            runtime.focus_selected_classic_control_arguments(focus_args(classic_toggle.value()), 1),
        )
        .unwrap_err();
        assert!(no_result.to_string().contains("returns no output"));
        let unavailable = futures::executor::block_on(
            runtime.focus_selected_classic_control_arguments(focus_args(classic_toggle.value()), 0),
        )
        .unwrap_err();
        assert!(unavailable
            .to_string()
            .contains("cannot acknowledge control keyboard focus"));
        // The fixture host can present figures; that is not a keyboard grant.

        let property = |name| {
            read(
                Some(&runtime),
                &selected(classic_toggle.value()),
                Some(name),
                "test",
            )
            .unwrap()
        };
        assert_eq!(property("Value"), Value::Num(7.0));
        let set_classic = |args: &[Value]| {
            futures::executor::block_on(set(
                Some(&runtime),
                &selected(classic_toggle.value()),
                FunctionArgumentView::from_slice(args),
                "test",
            ))
        };
        let string = Value::CharArray(runmat_value::CharArray::new_row("New string"));
        set_classic(&[
            Value::from("String"),
            string.clone(),
            Value::from("Value"),
            Value::Num(-4.0),
            Value::from("Min"),
            Value::Num(-4.0),
        ])
        .unwrap();
        assert!(
            focus.check(&runtime).is_err(),
            "a replaced scene cannot complete pending focus"
        );
        assert_eq!(property("Min"), Value::Num(-4.0));
        assert_eq!(property("Max"), Value::Num(7.0));
        assert_eq!(property("Value"), Value::Num(-4.0));
        assert_eq!(property("String"), string);
        assert!(set_classic(&[
            Value::from("Max"),
            Value::Num(-5.0),
            Value::from("String"),
            Value::from("Rejected edit"),
        ])
        .is_err());
        assert_eq!(property("Max"), Value::Num(7.0));
        assert_eq!(property("String"), string);
        let hidden_text = "x".repeat(runmat_plot::plots::app_control::MAX_APP_CONTROL_TEXT_BYTES);
        let invalid_hidden_text =
            runmat_value::CellArray::new(vec![char_row("Short"), char_row(&hidden_text)], 1, 2)
                .unwrap();
        let invalid_hidden_type =
            runmat_value::CellArray::new(vec![char_row("Short"), Value::Num(2.0)], 1, 2).unwrap();
        let before_hidden = current_figure_revision(ordinary_handle);
        for cells in [invalid_hidden_text, invalid_hidden_type] {
            assert!(set_classic(&[Value::from("String"), Value::Cell(cells)]).is_err());
            assert_eq!(current_figure_revision(ordinary_handle), before_hidden);
            assert_eq!(property("String"), string);
            painted(classic_toggle.value(), "New string");
        }
        assert!(
            futures::executor::block_on(try_delete(Some(&runtime), classic_toggle.value()))
                .unwrap()
        );
        assert!(AppControlFocusRequest::prepare(
            &runtime,
            focus_args(classic_toggle.value()),
            presenter
        )
        .is_err());
        let foreign =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(runtime.service_ports().clone());
        let before_foreign = current_figure_revision(ordinary_handle);
        let foreign_error = futures::executor::block_on(create_check_box(
            &foreign,
            FunctionArgumentView::from_slice(std::slice::from_ref(&ordinary)),
        ))
        .expect_err("an ordinary Figure alias never grants another Runtime authority");
        assert!(
            foreign_error
                .message()
                .contains("uicheckbox: Parent must be a live app figure"),
            "{foreign_error}"
        );
        assert_eq!(current_figure_revision(ordinary_handle), before_foreign);
        assert!(futures::executor::block_on(create_label(
            &foreign,
            FunctionArgumentView::from_slice(std::slice::from_ref(&ordinary)),
        ))
        .is_err());
        let tab_group = |runtime: &RuntimeContext, args: &[Value]| {
            futures::executor::block_on(create_tab_group(
                runtime,
                FunctionArgumentView::from_slice(args),
            ))
        };
        let make_tab = |args: &[Value]| {
            futures::executor::block_on(create_tab(
                &runtime,
                FunctionArgumentView::from_slice(args),
            ))
        };
        assert!(
            tab_group(&foreign, &[]).is_err(),
            "current Figure is not authority"
        );
        let tab_group_on_plot = tab_group(&runtime, &[]).unwrap();
        let selection = selected(tab_group_on_plot.value());
        assert!(selection.figure_receiver().shares_lease(&ordinary_receiver));
        assert_eq!(
            clone_figure(ordinary_handle).unwrap().kind(),
            FigureKind::Plot
        );
        let first_tab = make_tab(&[Value::from("Title"), Value::from("Run")]).unwrap();
        let tab_parent = |tab: &RootedValue| {
            read(
                Some(&runtime),
                &selected(tab.value()),
                Some("Parent"),
                "test",
            )
            .unwrap()
        };
        assert!(selected(&tab_parent(&first_tab))
            .receiver()
            .shares_lease(selection.receiver()));
        assert!(make_tab(&[Value::from("Parent"), ordinary.clone()]).is_err());
        let competing = tab_group(&runtime, &[Value::from("Parent"), ordinary.clone()]).unwrap();
        assert!(
            make_tab(&[]).is_err(),
            "ambiguous default does not choose by slot order"
        );
        let explicit_tab = make_tab(&[Value::from("Parent"), competing.value().clone()]).unwrap();
        assert!(selected(&tab_parent(&explicit_tab))
            .receiver()
            .shares_lease(selected(competing.value()).receiver()));
        for group in [tab_group_on_plot, competing] {
            assert!(
                futures::executor::block_on(try_delete(Some(&runtime), group.value())).unwrap()
            );
        }
        let label = futures::executor::block_on(create_label(
            &runtime,
            FunctionArgumentView::from_slice(&[
                ordinary.clone(),
                Value::from("Text"),
                Value::from("Threshold"),
            ]),
        ))
        .unwrap();
        let label = selected(label.value());
        assert_eq!(label.figure_handle(), ordinary_handle);
        let label_parent = read(Some(&runtime), &label, Some("Parent"), "test").unwrap();
        assert!(selected(&label_parent)
            .receiver()
            .shares_lease(&ordinary_receiver));
        assert_eq!(
            read(Some(&runtime), &label, Some("Text"), "test").unwrap(),
            Value::from("Threshold")
        );
        let group = futures::executor::block_on(create_button_group(
            &runtime,
            FunctionArgumentView::from_slice(&[
                Value::from("Parent"),
                ordinary.clone(),
                Value::from("Title"),
                Value::from("Filters"),
            ]),
        ))
        .unwrap();
        let group_selection = selected(group.value());
        assert_eq!(
            read(Some(&runtime), &group_selection, Some("Type"), "test").unwrap(),
            Value::CharArray(runmat_value::CharArray::new_row("uibuttongroup"))
        );
        let label_text = Value::StringArray(
            runmat_value::StringArray::new(vec!["Run".into(), "selection".into()], vec![2, 1])
                .unwrap(),
        );
        let rect = Value::Tensor(Tensor::new(vec![20.0, 30.0, 140.0, 60.0], vec![1, 4]).unwrap());
        let push = futures::executor::block_on(create_button(
            &runtime,
            FunctionArgumentView::from_slice(&[
                group.value().clone(),
                Value::from("push"),
                Value::from("Text"),
                label_text.clone(),
                Value::from("Tooltip"),
                label_text.clone(),
                Value::from("UserData"),
                Value::Num(19.0),
                Value::from("InnerPosition"),
                rect.clone(),
                Value::from("VerticalAlignment"),
                Value::from("top"),
                Value::from("FontWeight"),
                Value::from("bold"),
                Value::from("ButtonPushedFcn"),
                Value::from("42"),
            ]),
        ))
        .unwrap();
        let push_identity = selected(push.value());
        // uibutton Icon and IconAlignment through the uistyle icon ingress.
        // Each step selects the button afresh: a selection captures the scene
        // it was taken from, and every Icon change publishes a new scene.
        {
            let icon_property =
                |name| read(Some(&runtime), &selected(push.value()), Some(name), "test").unwrap();
            let assign = |name, value: Value| {
                futures::executor::block_on(set(
                    Some(&runtime),
                    &selected(push.value()),
                    FunctionArgumentView::from_slice(&[Value::from(name), value]),
                    "test",
                ))
            };
            let painted_icon = || {
                let selection = selected(push.value());
                let guard = registry();
                let state = selection.validate(&guard).unwrap();
                let slot = owned_slot(&runtime, &selection, state, "test").unwrap();
                let frame = state
                    .figure
                    .app_control_frames()
                    .iter()
                    .find(|frame| frame.slot == slot)
                    .unwrap();
                (frame.icon.clone(), frame.icon_alignment)
            };
            use runmat_plot::plots::{app_control::AppIconAlignment, figure::UiTableIcon};
            assert_eq!(
                icon_property("Icon"),
                Value::CharArray(runmat_value::CharArray::new_row(""))
            );
            assert_eq!(
                icon_property("IconAlignment"),
                Value::CharArray(runmat_value::CharArray::new_row("left"))
            );
            assign("Icon", Value::from("success")).unwrap();
            assert_eq!(icon_property("Icon"), Value::from("success"));
            assert_eq!(painted_icon().0, Some(UiTableIcon::Success));
            let pixels = Value::Tensor(
                Tensor::new(
                    (0..12).map(|i| f64::from(i) / 12.0).collect(),
                    vec![2, 2, 3],
                )
                .unwrap(),
            );
            assign("Icon", pixels.clone()).unwrap();
            assert_eq!(icon_property("Icon"), pixels);
            assert!(
                matches!(painted_icon().0, Some(UiTableIcon::Raster(image)) if image.size() == [2, 2])
            );
            // An image array of any size is accepted and scaled down to the
            // renderer bound, keeping its aspect ratio; reading Icon returns
            // the array as set.
            let large = Value::Tensor(
                Tensor::new(
                    (0..300 * 400 * 3).map(|i| f64::from(i % 7) / 6.0).collect(),
                    vec![300, 400, 3],
                )
                .unwrap(),
            );
            assign("Icon", large.clone()).unwrap();
            assert_eq!(icon_property("Icon"), large);
            assert!(
                matches!(painted_icon().0, Some(UiTableIcon::Raster(image)) if image.size() == [128, 96])
            );
            for alignment in AppIconAlignment::ALL {
                assign(
                    "IconAlignment",
                    Value::from(alignment.as_str().to_uppercase().as_str()),
                )
                .unwrap();
                assert_eq!(painted_icon().1, alignment);
                assert_eq!(
                    icon_property("IconAlignment"),
                    Value::CharArray(runmat_value::CharArray::new_row(alignment.as_str()))
                );
            }
            assert!(assign("IconAlignment", Value::from("middle")).is_err());
            assert!(assign("Icon", Value::from("none")).is_err());
            assert!(assign("Icon", Value::from("https://example.invalid/a.png")).is_err());
            assert!(assign("Icon", Value::from("icon.bmp")).is_err());
            assert!(
                painted_icon().0.is_some(),
                "a refused Icon leaves the current one"
            );
            assign("Icon", Value::from("")).unwrap();
            assert_eq!(painted_icon().0, None);
            assign("IconAlignment", Value::from("left")).unwrap();
        }
        let read_push = |property: &str| {
            read(
                Some(&runtime),
                &selected(push.value()),
                Some(property),
                "test",
            )
            .unwrap()
        };
        for (property, value) in [
            ("Text", label_text.clone()),
            ("Tooltip", label_text.clone()),
            ("UserData", Value::Num(19.0)),
            ("Position", rect.clone()),
            ("InnerPosition", rect.clone()),
            ("OuterPosition", rect),
            (
                "VerticalAlignment",
                Value::CharArray(runmat_value::CharArray::new_row("top")),
            ),
            (
                "FontWeight",
                Value::CharArray(runmat_value::CharArray::new_row("bold")),
            ),
            ("ButtonPushedFcn", Value::from("42")),
        ] {
            assert_eq!(read_push(property), value);
        }
        assert!(selected(&read_push("Parent"))
            .receiver()
            .shares_lease(group_selection.receiver()));
        let edit_push = |args: &[Value]| {
            futures::executor::block_on(set(
                Some(&runtime),
                &selected(push.value()),
                FunctionArgumentView::from_slice(args),
                "set",
            ))
        };
        edit_push(&[Value::from("Parent"), ordinary.clone()]).unwrap();
        let reparented_push = selected(push.value());
        assert!(reparented_push
            .receiver()
            .shares_lease(push_identity.receiver()));
        assert!(selected(&read_push("Parent"))
            .receiver()
            .shares_lease(&ordinary_receiver));
        let activate_push = || {
            let selection = selected(push.value());
            let GraphicsReceiverKind::AppControl { slot, .. } = selection.receiver().kind() else {
                panic!("expected exact push button receiver");
            };
            let scene = {
                let guard = registry();
                selection.validate(&guard).unwrap().scene_lease.clone()
            };
            request_activation(selection.figure_receiver(), &scene, slot).unwrap()
        };
        let pushes_before = executions.get();
        let ticket = activate_push().unwrap();
        futures::executor::block_on(queue.process()).unwrap();
        assert_eq!(
            futures::executor::block_on(ticket),
            Ok(GraphicsCallbackResult::Completed)
        );
        assert_eq!(executions.get(), pushes_before + 1);
        edit_push(&[Value::from("ButtonPushedFcn"), Value::from("")]).unwrap();
        assert!(activate_push().is_none());
        assert!(futures::executor::block_on(try_delete(Some(&runtime), push.value())).unwrap());
        let attach = |parent: &Value| {
            futures::executor::block_on(create_check_box(
                &runtime,
                FunctionArgumentView::from_slice(std::slice::from_ref(parent)),
            ))
            .unwrap()
        };
        let direct = attach(&ordinary);
        let grouped = attach(group.value());
        assert_eq!(
            clone_figure(ordinary_handle).unwrap().kind(),
            FigureKind::Plot
        );
        let direct_parent = read(
            Some(&runtime),
            &selected(direct.value()),
            Some("Parent"),
            "test",
        )
        .unwrap();
        assert!(selected(&direct_parent)
            .receiver()
            .shares_lease(&ordinary_receiver));
        let grouped_parent = read(
            Some(&runtime),
            &selected(grouped.value()),
            Some("Parent"),
            "test",
        )
        .unwrap();
        assert!(selected(&grouped_parent)
            .receiver()
            .shares_lease(group_selection.receiver()));
        let direct_identity = selected(direct.value());
        for destination in [group.value(), &ordinary] {
            futures::executor::block_on(set(
                Some(&runtime),
                &selected(direct.value()),
                FunctionArgumentView::from_slice(&[Value::from("Parent"), destination.clone()]),
                "set",
            ))
            .unwrap();
            assert!(selected(direct.value())
                .receiver()
                .shares_lease(direct_identity.receiver()));
        }
        let child = read(
            Some(&runtime),
            &selected(group.value()),
            Some("Children"),
            "test",
        )
        .unwrap();
        let grouped_receiver = selected(grouped.value());
        assert!(selected(&child)
            .receiver()
            .shares_lease(grouped_receiver.receiver()));
        let make_group_label = |runtime: &RuntimeContext, args: &[Value]| {
            futures::executor::block_on(create_label(
                runtime,
                FunctionArgumentView::from_slice(args),
            ))
        };
        let grouped_label_args = [
            group.value().clone(),
            Value::from("Text"),
            Value::from("Group label"),
        ];
        assert!(make_group_label(&foreign, &grouped_label_args).is_err());
        let positional_label = make_group_label(&runtime, &grouped_label_args).unwrap();
        let named_label = make_group_label(
            &runtime,
            &[
                Value::from("Text"),
                Value::from("Named group label"),
                Value::from("Parent"),
                group.value().clone(),
            ],
        )
        .unwrap();
        let label_identity = |label: &RootedValue, parent| {
            let current = selected(label.value());
            assert_eq!(current.figure_handle(), ordinary_handle);
            let actual_parent = read(Some(&runtime), &current, Some("Parent"), "get").unwrap();
            assert!(selected(&actual_parent).receiver().shares_lease(parent));
            current.receiver().clone()
        };
        let positional_identity = label_identity(&positional_label, group_selection.receiver());
        let named_identity = label_identity(&named_label, group_selection.receiver());
        for (parent, parent_receiver) in [
            (&ordinary, &ordinary_receiver),
            (group.value(), group_selection.receiver()),
        ] {
            futures::executor::block_on(set(
                Some(&runtime),
                &selected(named_label.value()),
                FunctionArgumentView::from_slice(&[Value::from("Parent"), parent.clone()]),
                "set",
            ))
            .unwrap();
            assert!(label_identity(&named_label, parent_receiver).shares_lease(&named_identity));
        }
        assert_eq!(
            clone_figure(ordinary_handle).unwrap().kind(),
            FigureKind::Plot
        );
        let start = |selection: &GraphicsPropertySelection| {
            let GraphicsReceiverKind::AppControl { slot, .. } = selection.receiver().kind() else {
                panic!("expected a check box");
            };
            let scene = {
                let guard = registry();
                selection.validate(&guard).unwrap().scene_lease.clone()
            };
            request_activation(selection.figure_receiver(), &scene, slot)
                .unwrap()
                .unwrap()
        };
        let pending = start(&selected(grouped.value()));
        assert!(futures::executor::block_on(try_delete(Some(&runtime), group.value())).unwrap());
        futures::executor::block_on(queue.process()).unwrap();
        assert_eq!(
            futures::executor::block_on(pending),
            Err(GraphicsCallbackHostFailure::Retired)
        );
        assert!(!graphics_receiver_valid(grouped_receiver.receiver()));
        assert!(!graphics_receiver_valid(&positional_identity));
        assert!(!graphics_receiver_valid(&named_identity));
        let direct = selected(direct.value());
        let pending = start(&direct);
        clear_figure(Some(ordinary_handle)).unwrap();
        futures::executor::block_on(queue.process()).unwrap();
        assert_eq!(
            futures::executor::block_on(pending),
            Err(GraphicsCallbackHostFailure::Retired)
        );
        assert!(!graphics_receiver_valid(direct.receiver()));
        assert!(!graphics_receiver_valid(label.receiver()));
        assert!(graphics_receiver_valid(&ordinary_receiver));
        close_figure(Some(ordinary_handle)).unwrap();

        let previous = current_figure_handle();
        let previous_count = registry().figures.len();
        let fresh_count = host.fresh_admissions.get();
        let first_frames = host.first_app_frames.get();
        let requests = lazy_surface.requests.get();
        let abandoned = lazy_surface.abandoned.get();
        let committed = lazy_surface.committed.get();
        lazy_surface.dormant.set(true);
        assert!(runtime.service_ports().graphics_presentation().is_none());
        assert!(runtime
            .service_ports()
            .require_graphics_presentation("drawnow")
            .is_err());
        assert!(runtime
            .service_ports()
            .clone()
            .without_graphics_presentation()
            .require_fresh_app_figure_presentation("uilabel")
            .is_err());
        reset_recent_figures();
        let label_args = [Value::from("Text"), Value::from("Implicit")];
        let make_implicit =
            || create_label(&runtime, FunctionArgumentView::from_slice(&label_args));
        assert!(futures::executor::block_on(create_label(
            &runtime,
            FunctionArgumentView::from_slice(&[Value::from("OuterPosition"), Value::Num(1.0)]),
        ))
        .is_err());
        assert_eq!(host.fresh_admissions.get(), fresh_count);
        host.refuse.set(true);
        assert!(futures::executor::block_on(make_implicit()).is_err());
        host.refuse.set(false);
        assert_eq!(host.first_app_frames.get(), first_frames);
        assert_eq!(registry().figures.len(), previous_count);
        assert_eq!(current_figure_handle(), previous);
        assert!(take_recent_figures().is_empty());

        // Mount can span polls of a normal invocation. There is no provisional
        // Figure, graphics event or host paint until that exact request resolves.
        lazy_surface.pending.set(true);
        {
            let cancel = runmat_execution::cancellation::CancellationSource::new();
            let invocation = runtime.clone().with_cancellation_token(cancel.token());
            let mut future = std::pin::pin!(create_label(
                &invocation,
                FunctionArgumentView::from_slice(&label_args),
            ));
            let mut context = Context::from_waker(futures::task::noop_waker_ref());
            assert!(future.as_mut().poll(&mut context).is_pending());
            assert_eq!(lazy_surface.requests.get(), requests + 1);
            assert_eq!(registry().figures.len(), previous_count);
            assert_eq!(current_figure_handle(), previous);
            assert_eq!(host.first_app_frames.get(), first_frames);
            assert!(take_recent_figures().is_empty());
            assert!(cancel.cancel(runmat_execution::CancellationReason::User));
            assert!(matches!(
                future.as_mut().poll(&mut context),
                Poll::Ready(Err(_))
            ));
        }
        assert_eq!(lazy_surface.abandoned.get(), abandoned + 1);
        assert_eq!(lazy_surface.committed.get(), committed);
        lazy_surface.pending.set(false);

        // This is the actual selected presentation future. Its first request
        // carries the finished Label; dropping it abandons only its unreturned
        // Figure without a creation or close event.
        host.pending_frame.set(true);
        let candidate = {
            let mut future = std::pin::pin!(make_implicit());
            let mut context = Context::from_waker(futures::task::noop_waker_ref());
            assert!(future.as_mut().poll(&mut context).is_pending());
            assert_eq!(host.first_app_frames.get(), first_frames + 1);
            let candidate = host.last_receiver.borrow().clone().unwrap();
            let GraphicsReceiverKind::Figure { figure } = candidate.kind() else {
                panic!("fresh host request must select its Figure");
            };
            let snapshot = clone_figure(FigureHandle::from(figure)).unwrap();
            assert_eq!(snapshot.app_control_frames()[0].text, "Implicit");
            assert_eq!(current_figure_handle(), previous);
            assert!(take_recent_figures().is_empty());
            candidate
        };
        assert!(!graphics_receiver_valid(&candidate));
        assert!(host
            .retired
            .borrow()
            .as_ref()
            .unwrap()
            .shares_lease(&candidate));
        assert_eq!(registry().figures.len(), previous_count);
        assert_eq!(current_figure_handle(), previous);
        assert!(take_recent_figures().is_empty());
        assert_eq!(lazy_surface.abandoned.get(), abandoned + 2);
        assert_eq!(lazy_surface.committed.get(), committed);
        host.pending_frame.set(false);

        let label = futures::executor::block_on(make_implicit()).unwrap();
        assert_eq!(host.first_app_frames.get(), first_frames + 2);
        assert_eq!(lazy_surface.requests.get(), requests + 3);
        assert_eq!(lazy_surface.abandoned.get(), abandoned + 2);
        assert_eq!(lazy_surface.committed.get(), committed + 1);
        assert!(runtime.service_ports().graphics_presentation().is_some());
        let label = selected(label.value());
        assert_ne!(label.figure_handle(), current.figure_handle());
        assert_eq!(current_figure_handle(), label.figure_handle());
        assert_eq!(take_recent_figures(), vec![label.figure_handle()]);
        assert_eq!(
            read(Some(&runtime), &label, Some("Text"), "test").unwrap(),
            Value::from("Implicit")
        );
        let rect = |coordinates: [f64; 4]| {
            Value::Tensor(Tensor::new(coordinates.to_vec(), vec![1, 4]).unwrap())
        };
        assert_eq!(
            read(Some(&runtime), &label, Some("InnerPosition"), "test").unwrap(),
            rect([100.0, 100.0, 31.0, 22.0])
        );
        let char_row = |text| Value::CharArray(runmat_value::CharArray::new_row(text));
        assert_eq!(
            read(Some(&runtime), &label, Some("VerticalAlignment"), "test").unwrap(),
            char_row("center")
        );
        assert_eq!(
            read(Some(&runtime), &label, Some("FontAngle"), "test").unwrap(),
            char_row("normal")
        );
        assert_eq!(
            read(Some(&runtime), &label, Some("FontWeight"), "test").unwrap(),
            char_row("normal")
        );
        assert_eq!(
            read(Some(&runtime), &label, Some("FontName"), "test").unwrap(),
            char_row("proportional")
        );
        assert_eq!(
            read(Some(&runtime), &label, Some("Tooltip"), "test").unwrap(),
            char_row("")
        );
        assert_eq!(
            read(Some(&runtime), &label, Some("UserData"), "test").unwrap(),
            Value::Tensor(Tensor::zeros(vec![0, 0]))
        );
        assert_eq!(
            read(Some(&runtime), &label, Some("Tag"), "test").unwrap(),
            Value::string("")
        );
        assert_eq!(
            read(Some(&runtime), &label, Some("BackgroundColor"), "test").unwrap(),
            char_row("none")
        );
        let retired_parent = read(Some(&runtime), &label, Some("Parent"), "test").unwrap();
        close_figure_receiver("test", label.figure_receiver()).unwrap();
        reset_recent_figures();
        let count_before_retired_parent = registry().figures.len();
        let admissions_before_retired_parent = host.fresh_admissions.get();
        assert!(futures::executor::block_on(create_label(
            &runtime,
            FunctionArgumentView::from_slice(&[Value::from("Parent"), retired_parent]),
        ))
        .is_err());
        assert_eq!(registry().figures.len(), count_before_retired_parent);
        assert_eq!(
            host.fresh_admissions.get(),
            admissions_before_retired_parent
        );
        assert!(take_recent_figures().is_empty());
        let named_position = rect([10.0, 20.0, 140.0, 28.0]);
        let rgb =
            |channels: [f64; 3]| Value::Tensor(Tensor::new(channels.to_vec(), vec![1, 3]).unwrap());
        let orange = [1.0, 136.0 / 255.0, 0.0];
        let named_label = futures::executor::block_on(create_label(
            &runtime,
            FunctionArgumentView::from_slice(&[
                Value::from("Enable"),
                Value::from("off"),
                Value::from("Parent"),
                parent.value().clone(),
                Value::from("InnerPosition"),
                named_position.clone(),
                Value::from("VerticalAlignment"),
                Value::from("top"),
                Value::from("FontAngle"),
                Value::from("italic"),
                Value::from("FontWeight"),
                Value::from("bold"),
                Value::from("FontName"),
                Value::from("Fixture Mono"),
                Value::from("FontColor"),
                char_row("#F80"),
                Value::from("BackgroundColor"),
                Value::string("g"),
            ]),
        ))
        .unwrap();
        let selection = selected(named_label.value());
        assert!(selection
            .figure_receiver()
            .shares_lease(current.figure_receiver()));
        assert_eq!(
            read(Some(&runtime), &selection, Some("Type"), "test").unwrap(),
            Value::CharArray(runmat_value::CharArray::new_row("uilabel"))
        );
        for property in ["Position", "InnerPosition", "OuterPosition"] {
            assert_eq!(
                read(Some(&runtime), &selection, Some(property), "test").unwrap(),
                named_position
            );
        }
        assert_eq!(
            read(Some(&runtime), &selection, Some("Enable"), "test").unwrap(),
            Value::Bool(false)
        );
        assert_eq!(
            read(
                Some(&runtime),
                &selection,
                Some("VerticalAlignment"),
                "test"
            )
            .unwrap(),
            char_row("top")
        );
        assert_eq!(
            read(Some(&runtime), &selection, Some("FontAngle"), "test").unwrap(),
            char_row("italic")
        );
        assert_eq!(
            read(Some(&runtime), &selection, Some("FontWeight"), "test").unwrap(),
            char_row("bold")
        );
        assert_eq!(
            read(Some(&runtime), &selection, Some("FontName"), "test").unwrap(),
            char_row("Fixture Mono")
        );
        let current_colors = |selection: &GraphicsPropertySelection| {
            ["FontColor", "BackgroundColor"]
                .map(|key| read(Some(&runtime), selection, Some(key), "get").unwrap())
        };
        assert_eq!(
            current_colors(&selection),
            [rgb(orange), rgb([0.0, 1.0, 0.0])]
        );
        let attempts = host.presented.get();
        assert!(futures::executor::block_on(set(
            Some(&runtime),
            &selection,
            FunctionArgumentView::from_slice(&[Value::from("FontName"), Value::from("\n")]),
            "test",
        ))
        .is_err());
        for invalid in [
            Value::string("#+01234"),
            rgb([1.0, 0.0, 1.1]),
            Value::Tensor(Tensor::new(vec![1.0, 0.0, 1.0], vec![3, 1]).unwrap()),
        ] {
            assert!(futures::executor::block_on(set(
                Some(&runtime),
                &selection,
                FunctionArgumentView::from_slice(&[
                    Value::from("BackgroundColor"),
                    Value::string("none"),
                    Value::from("FontColor"),
                    invalid,
                ]),
                "set",
            ))
            .is_err());
        }
        assert_eq!(
            current_colors(&selection),
            [rgb(orange), rgb([0.0, 1.0, 0.0])]
        );
        assert_eq!(host.presented.get(), attempts);
        let changed_position = rect([50.0, 75.0, 90.0, 24.0]);
        futures::executor::block_on(set(
            Some(&runtime),
            &selection,
            FunctionArgumentView::from_slice(&[
                Value::from("Enable"),
                Value::Bool(true),
                Value::from("InnerPosition"),
                changed_position.clone(),
                Value::from("VerticalAlignment"),
                Value::from("bottom"),
                Value::from("FontAngle"),
                Value::from("normal"),
                Value::from("FontWeight"),
                Value::from("normal"),
                Value::from("FontName"),
                Value::from("monospace"),
                Value::from("BackgroundColor"),
                Value::string("none"),
                Value::from("FontColor"),
                Value::string("#ff8800"),
            ]),
            "test",
        ))
        .unwrap();
        let selection = selected(named_label.value());
        assert_eq!(current_colors(&selection), [rgb(orange), char_row("none")]);
        let GraphicsReceiverKind::AppControl { slot, .. } = selection.receiver().kind() else {
            unreachable!("selected Label is an app control")
        };
        let snapshot = clone_figure(selection.figure_handle()).unwrap();
        let painted = snapshot
            .app_control_frames()
            .iter()
            .find(|frame| frame.slot == slot)
            .unwrap();
        assert_eq!(painted.font_color, Some(orange));
        assert_eq!(painted.background_color, None);
        let attempts = host.presented.get();
        futures::executor::block_on(set(
            Some(&runtime),
            &selection,
            FunctionArgumentView::from_slice(&[Value::from("FontColor"), rgb(orange)]),
            "set",
        ))
        .unwrap();
        assert_eq!(
            host.presented.get(),
            attempts,
            "the equivalent RGB row leaves the same scene current"
        );
        assert_eq!(
            read(Some(&runtime), &selection, Some("FontName"), "test").unwrap(),
            char_row("monospace")
        );
        assert_eq!(
            read(Some(&runtime), &selection, Some("Position"), "test").unwrap(),
            changed_position
        );
        assert_eq!(
            read(Some(&runtime), &selection, Some("Enable"), "test").unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            read(
                Some(&runtime),
                &selection,
                Some("VerticalAlignment"),
                "test"
            )
            .unwrap(),
            char_row("bottom")
        );
        assert_eq!(
            read(Some(&runtime), &selection, Some("FontAngle"), "test").unwrap(),
            char_row("normal")
        );
        assert_eq!(
            read(Some(&runtime), &selection, Some("FontWeight"), "test").unwrap(),
            char_row("normal")
        );
        assert!(futures::executor::block_on(set(
            Some(&runtime),
            &selection,
            FunctionArgumentView::from_slice(&[Value::from("FontWeight"), Value::from("light")]),
            "test",
        ))
        .is_err());
        for readonly in ["Type", "OuterPosition"] {
            assert!(futures::executor::block_on(set(
                Some(&runtime),
                &selection,
                FunctionArgumentView::from_slice(&[Value::from(readonly), named_position.clone()]),
                "test",
            ))
            .is_err());
        }

        let strings = Value::StringArray(
            StringArray::from_elements_unbounded(
                vec![
                    runmat_value::StringElement::from("High"),
                    runmat_value::StringElement::Missing,
                ],
                vec![2, 1],
            )
            .unwrap(),
        );
        let data = Value::Struct(runmat_value::StructValue::from_fields_unbounded([(
            "samples".into(),
            strings.clone(),
        )]));
        let roots_before_typed_label = runtime.state().graphics_values.borrow().len();
        let typed_label = futures::executor::block_on(create_label(
            &runtime,
            FunctionArgumentView::from_slice(&[
                parent.value().clone(),
                Value::from("Text"),
                strings.clone(),
                Value::from("Tooltip"),
                strings.clone(),
                Value::from("UserData"),
                data.clone(),
                Value::from("Tag"),
                char_row("temperature"),
            ]),
        ))
        .unwrap();
        let tooltip = || {
            read(
                Some(&runtime),
                &selected(typed_label.value()),
                Some("Tooltip"),
                "test",
            )
            .unwrap()
        };
        assert_eq!(tooltip(), strings);
        let user_data = || {
            read(
                Some(&runtime),
                &selected(typed_label.value()),
                Some("UserData"),
                "test",
            )
            .unwrap()
        };
        assert_eq!(user_data(), data);
        let selection = selected(typed_label.value());
        let tag = || read(Some(&runtime), &selection, Some("Tag"), "test").unwrap();
        assert_eq!(tag(), Value::string("temperature"));
        let other = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        assert!(read(Some(&other), &selection, Some("UserData"), "test").is_err());
        let presented = host.presented.get();
        host.refuse.set(true);
        futures::executor::block_on(set(
            Some(&runtime),
            &selection,
            FunctionArgumentView::from_slice(&[
                Value::from("UserData"),
                Value::Bool(true),
                Value::from("Tag"),
                Value::string("pressure"),
            ]),
            "test",
        ))
        .unwrap();
        assert!(selection.ensure_current().is_ok());
        assert_eq!(host.presented.get(), presented);
        assert_eq!(tag(), Value::string("pressure"));
        assert!(futures::executor::block_on(set(
            Some(&runtime),
            &selection,
            FunctionArgumentView::from_slice(&[
                Value::from("UserData"),
                data.clone(),
                Value::from("Tag"),
                char_row("unpublished"),
                Value::from("Text"),
                char_row("Do not commit"),
            ]),
            "test",
        ))
        .is_err());
        host.refuse.set(false);
        assert_eq!(user_data(), Value::Bool(true));
        assert_eq!(tag(), Value::string("pressure"));
        assert_eq!(
            runtime.state().graphics_values.borrow().len(),
            roots_before_typed_label + 4,
            "replacement and refused updates must retire their old or unpublished roots"
        );
        let check_label_text = |expected: &Value, painted: &str| {
            let selection = selected(typed_label.value());
            assert_eq!(
                &read(Some(&runtime), &selection, Some("Text"), "test").unwrap(),
                expected
            );
            let guard = registry();
            let state = selection.validate(&guard).unwrap();
            let slot = owned_slot(&runtime, &selection, state, "test").unwrap();
            assert_eq!(
                state
                    .figure
                    .app_control_frames()
                    .iter()
                    .find(|frame| frame.slot == slot)
                    .unwrap()
                    .text,
                painted
            );
        };
        let set_label_text = |value: &Value| {
            futures::executor::block_on(set(
                Some(&runtime),
                &selected(typed_label.value()),
                FunctionArgumentView::from_slice(&[Value::from("Text"), value.clone()]),
                "test",
            ))
        };
        check_label_text(&strings, "High\n<missing>");
        let equivalent_char = char_row("High\n<missing>");
        set_label_text(&equivalent_char).unwrap();
        check_label_text(&equivalent_char, "High\n<missing>");

        let cells = Value::Cell(
            runmat_value::CellArray::from_column_major(
                vec![char_row("A"), char_row("B"), char_row("C"), char_row("D")],
                vec![2, 2],
            )
            .unwrap(),
        );
        set_label_text(&cells).unwrap();
        check_label_text(&cells, "A\nB\nC\nD");
        assert_eq!(tooltip(), strings, "Text cannot replace the Tooltip value");

        let observations = |shape| {
            crate::builtins::table::categorical_from_args(FunctionArgumentView::from_slice(&[
                Value::StringArray(
                    StringArray::new(
                        vec!["High".into(), "Low".into(), "High".into(), "Mid".into()],
                        shape,
                    )
                    .unwrap(),
                ),
            ]))
            .unwrap()
        };
        let categories = observations(vec![4, 1]);
        futures::executor::block_on(set(
            Some(&runtime),
            &selected(typed_label.value()),
            FunctionArgumentView::from_slice(&[
                Value::from("Text"),
                categories.clone(),
                Value::from("Tooltip"),
                cells.clone(),
            ]),
            "test",
        ))
        .unwrap();
        check_label_text(&categories, "High\nLow\nHigh\nMid");
        assert_eq!(tooltip(), cells);
        assert!(futures::executor::block_on(set(
            Some(&runtime),
            &selected(typed_label.value()),
            FunctionArgumentView::from_slice(&[
                Value::from("Text"),
                strings.clone(),
                Value::from("Tooltip"),
                Value::Num(1.0),
            ]),
            "test",
        ))
        .is_err());
        check_label_text(&categories, "High\nLow\nHigh\nMid");
        assert_eq!(tooltip(), cells);
        assert!(set_label_text(&observations(vec![2, 2])).is_err());
        assert!(set_label_text(&Value::Cell(
            runmat_value::CellArray::new(vec![Value::Num(1.)], 1, 1).unwrap(),
        ))
        .is_err());
        let categorical_with_unused = |unused: String| {
            crate::builtins::table::categorical_from_args(FunctionArgumentView::from_slice(&[
                Value::StringArray(StringArray::new(vec!["High".into()], vec![1, 1]).unwrap()),
                Value::StringArray(
                    StringArray::new(vec!["High".into(), unused], vec![1, 2]).unwrap(),
                ),
            ]))
            .unwrap()
        };
        check_label_text(&categories, "High\nLow\nHigh\nMid");
        let unused = categorical_with_unused("Never projected".into());
        set_label_text(&unused).unwrap();
        check_label_text(&unused, "High");
        let oversized = categorical_with_unused(
            "x".repeat(runmat_plot::plots::app_control::MAX_APP_CONTROL_TEXT_BYTES),
        );
        assert!(set_label_text(&oversized).is_err());
        check_label_text(&unused, "High");
        assert!(
            futures::executor::block_on(try_delete(Some(&runtime), typed_label.value())).unwrap()
        );
        assert_eq!(
            runtime.state().graphics_values.borrow().len(),
            roots_before_typed_label
        );

        let panel = |container: &Value, title: &str| {
            futures::executor::block_on(create_panel(
                &runtime,
                FunctionArgumentView::from_slice(&[
                    container.clone(),
                    Value::from("Title"),
                    Value::from(title),
                ]),
            ))
            .unwrap()
        };
        let outer = panel(parent.value(), "Inputs");
        let inner = panel(outer.value(), "Materials");
        let children = |parent: &Value| {
            let args = [parent.clone(), Value::from("Children")];
            futures::executor::block_on(crate::builtins::plotting::get::get_builtin_async(
                crate::call::BuiltinArguments::from_borrowed(&args, Some(&runtime)).unwrap(),
            ))
            .unwrap()
        };
        assert!(matches!(
            children(inner.value()),
            Value::ObjectArray(array) if array.is_empty() &&
                array.class_name().is(runmat_types::standard::GRAPHICS_PLACEHOLDER)
        ));
        let outer_label = futures::executor::block_on(create_label(
            &runtime,
            FunctionArgumentView::from_slice(&[
                outer.value().clone(),
                Value::from("Visible"),
                Value::Bool(false),
                Value::from("Tag"),
                char_row("Sensor.B"),
            ]),
        ))
        .unwrap();
        let nested = futures::executor::block_on(create_button(
            &runtime,
            FunctionArgumentView::from_slice(&[inner.value().clone(), Value::from("state")]),
        ))
        .unwrap();
        let owned_children = RootedValue::in_context(children(outer.value()), &runtime).unwrap();
        let Value::ObjectArray(mixed) = owned_children.value() else {
            panic!("mixed Children must use a graphics handle array");
        };
        assert_eq!(mixed.shape(), &[2, 1]);
        assert!(mixed
            .class_name()
            .is(runmat_types::standard::GRAPHICS_HANDLE));
        assert!(read(
            Some(&other),
            &selected(outer.value()),
            Some("Children"),
            "test"
        )
        .is_err());
        for (actual, expected) in mixed
            .data()
            .iter()
            .zip([outer_label.value(), inner.value()])
        {
            assert!(selected(actual)
                .receiver()
                .shares_lease(selected(expected).receiver()));
        }
        let subset = crate::execution::object_array::select(
            mixed,
            [1usize].into_iter(),
            &[1, 1],
            Some(&runtime),
        )
        .unwrap();
        assert!(matches!(subset.value(), Value::ObjectArray(array)
            if array.class_name().is(runmat_types::standard::UI_PANEL)));
        assert!(selected(&children(inner.value()))
            .receiver()
            .shares_lease(selected(nested.value()).receiver()));
        let selected_nested = selected(nested.value());
        let search = |args: &[Value]| {
            futures::executor::block_on(crate::builtins::plotting::findobj::findobj_builtin_async(
                crate::call::BuiltinArguments::from_borrowed(args, Some(&runtime)).unwrap(),
            ))
        };
        assert_eq!(
            search(&[outer.value().clone(), Value::from("flat")]).unwrap(),
            *outer.value()
        );
        assert_eq!(
            mixed.data(),
            &[outer_label.value().clone(), inner.value().clone()]
        );
        assert!(matches!(
            search(&[outer.value().clone()]).unwrap(),
            Value::ObjectArray(array) if array.data() == [
                outer.value().clone(), outer_label.value().clone(),
                inner.value().clone(), nested.value().clone(),
            ]
        ));
        let find_nested = [
            outer.value().clone(),
            Value::from("-depth"),
            Value::Num(2.0),
            Value::from("Type"),
            Value::from("UISTATEBUTTON"),
        ];
        assert_eq!(search(&find_nested).unwrap(), *nested.value());
        let mut too_shallow = find_nested;
        too_shallow[2] = Value::Num(1.0);
        assert!(matches!(
            search(&too_shallow).unwrap(),
            Value::ObjectArray(array) if array.is_empty() &&
                array.class_name().is(runmat_types::standard::GRAPHICS_PLACEHOLDER)
        ));
        assert_eq!(
            search(&[
                outer.value().clone(),
                Value::from("-regexp"),
                Value::from("Type"),
                Value::from("^uilabel$"),
            ])
            .unwrap(),
            *outer_label.value(),
        );
        assert_eq!(
            search(&[
                outer.value().clone(),
                Value::from("Tag"),
                char_row("Sensor.B"),
            ])
            .unwrap(),
            *outer_label.value(),
        );
        assert_eq!(
            search(&[
                outer.value().clone(),
                Value::from("-regexp"),
                Value::from("Tag"),
                Value::from("^Sensor[.]B$"),
                Value::from("-and"),
                Value::from("Type"),
                Value::from("UILABEL"),
            ])
            .unwrap(),
            *outer_label.value(),
        );
        assert!(matches!(
            search(&[outer.value().clone(), Value::from("Tag"), char_row("sensor.b")]).unwrap(),
            Value::ObjectArray(array) if array.is_empty()
        ));
        assert_eq!(
            search(&[
                outer.value().clone(),
                Value::from("Name"),
                Value::from("Sensor.B"),
            ])
            .unwrap_err()
            .identifier(),
            Some("RunMat:findobj:InvalidArgument")
        );
        assert!(search(std::slice::from_ref(owned_children.value())).is_err());
        {
            let _foreign = other.enter();
            assert!(search(std::slice::from_ref(outer.value())).is_err());
        }
        assert!(futures::executor::block_on(create_label(
            &runtime,
            FunctionArgumentView::from_slice(std::slice::from_ref(nested.value())),
        ))
        .is_err());
        let direct_parent = read(Some(&runtime), &selected_nested, Some("Parent"), "test").unwrap();
        assert_eq!(direct_parent, *inner.value());
        assert!(selected(&direct_parent)
            .receiver()
            .shares_lease(selected(inner.value()).receiver()));
        let ancestor = |source: &Value, kind: &str, toplevel: bool| {
            let mut args = vec![source.clone(), Value::from(kind)];
            if toplevel {
                args.push(Value::from("toplevel"));
            }
            crate::builtins::plotting::ancestor::ancestor_builtin(
                Some(runtime.clone()),
                crate::call::BuiltinArguments::from_borrowed(&args, Some(&runtime)).unwrap(),
            )
            .unwrap()
        };
        assert_eq!(
            ancestor(nested.value(), "uistatebutton", false),
            *nested.value(),
            "a matching input keeps the original handle"
        );
        for (kind, toplevel, expected) in [
            ("uipanel", false, inner.value()),
            ("uipanel", true, outer.value()),
            ("figure", false, parent.value()),
        ] {
            let actual = ancestor(nested.value(), kind, toplevel);
            assert!(selected(&actual)
                .receiver()
                .shares_lease(selected(expected).receiver()));
        }
        assert_eq!(ancestor(nested.value(), "root", false), Value::Num(0.0));
        assert_eq!(
            read(
                Some(&runtime),
                &selected(outer.value()),
                Some("Title"),
                "test"
            )
            .unwrap(),
            Value::from("Inputs")
        );
        let update_visibility = |visible| {
            futures::executor::block_on(set(
                Some(&runtime),
                &selected(outer.value()),
                FunctionArgumentView::from_slice(&[Value::from("Visible"), Value::Bool(visible)]),
                "set",
            ))
            .unwrap();
        };
        let request_nested = || {
            let selected = selected(nested.value());
            let GraphicsReceiverKind::AppControl { slot, .. } = selected.receiver().kind() else {
                panic!("expected live nested button");
            };
            let scene = {
                let guard = registry();
                selected.validate(&guard).unwrap().scene_lease.clone()
            };
            request_activation(selected.figure_receiver(), &scene, slot).unwrap()
        };
        update_visibility(false);
        assert!(request_nested().is_none());
        update_visibility(true);
        let queued = request_nested().unwrap();
        let inner_receiver = selected(inner.value()).receiver().clone();
        assert!(futures::executor::block_on(try_delete(Some(&runtime), outer.value())).unwrap());
        assert!(!graphics_receiver_valid(&inner_receiver));
        assert!(!graphics_receiver_valid(selected_nested.receiver()));
        assert!(search(std::slice::from_ref(outer.value())).is_err());
        assert!(mixed.data().iter().all(|value| matches!(
            value,
            Value::HandleObject(handle) if !crate::is_handle_valid(handle)
        )));
        assert!(matches!(
            ancestor(nested.value(), "figure", false),
            Value::Tensor(tensor) if tensor.is_empty()
        ));
        assert!(graphics_receiver_valid(successor.receiver()));
        futures::executor::block_on(queue.process()).unwrap();
        assert_eq!(
            futures::executor::block_on(queued),
            Err(GraphicsCallbackHostFailure::Retired)
        );

        let before_tab_lifecycle = executions.get();
        let group = futures::executor::block_on(create_tab_group(
            &runtime,
            FunctionArgumentView::from_slice(&[
                parent.value().clone(),
                Value::from("TabLocation"),
                Value::from("left"),
                Value::from("SelectionChangedFcn"),
                Value::from("42"),
                Value::from("Tag"),
                Value::from("lifecycle_group"),
                Value::from("CreateFcn"),
                Value::from("group_create"),
                Value::from("DeleteFcn"),
                Value::from("group_delete"),
            ]),
        ))
        .unwrap();
        assert_eq!(executions.get(), before_tab_lifecycle + 1);
        futures::executor::block_on(set(
            Some(&runtime),
            &selected(group.value()),
            FunctionArgumentView::from_slice(&[Value::from("CreateFcn"), Value::from("42")]),
            "set",
        ))
        .unwrap();
        assert_eq!(
            executions.get(),
            before_tab_lifecycle + 1,
            "setting CreateFcn is silent"
        );
        let selected_tab = || {
            read(
                Some(&runtime),
                &selected(group.value()),
                Some("SelectedTab"),
                "test",
            )
            .unwrap()
        };
        assert!(matches!(selected_tab(), Value::Tensor(value) if value.is_empty()));
        let tab = |title: &str, tag: &str, create: &str, delete: &str| {
            futures::executor::block_on(create_tab(
                &runtime,
                FunctionArgumentView::from_slice(&[
                    group.value().clone(),
                    Value::from("Title"),
                    Value::from(title),
                    Value::from("Tag"),
                    Value::from(tag),
                    Value::from("CreateFcn"),
                    Value::from(create),
                    Value::from("DeleteFcn"),
                    Value::from(delete),
                ]),
            ))
            .unwrap()
        };
        let first = tab(
            "Overview",
            "lifecycle_first",
            "first_tab_create",
            "first_tab_delete",
        );
        let second = tab("Settings", "lifecycle_second", "", "second_tab_delete");
        assert_eq!(executions.get(), before_tab_lifecycle + 2);
        assert_eq!(
            read(
                Some(&runtime),
                &selected(first.value()),
                Some("CreateFcn"),
                "get"
            )
            .unwrap(),
            Value::from("first_tab_create")
        );
        assert_eq!(
            read(
                Some(&runtime),
                &selected(group.value()),
                Some("DeleteFcn"),
                "get"
            )
            .unwrap(),
            Value::from("group_delete")
        );
        let tab_children = RootedValue::in_context(children(group.value()), &runtime).unwrap();
        let Value::ObjectArray(tab_children) = tab_children.value() else {
            panic!("tab group with two tabs must return both Children");
        };
        assert!(tab_children.class_name().is(runmat_types::standard::UI_TAB));
        for (actual, expected) in tab_children
            .data()
            .iter()
            .zip([first.value(), second.value()])
        {
            assert!(selected(actual)
                .receiver()
                .shares_lease(selected(expected).receiver()));
        }
        assert!(selected(&selected_tab())
            .receiver()
            .shares_lease(selected(first.value()).receiver()));
        let inactive = futures::executor::block_on(create_button(
            &runtime,
            FunctionArgumentView::from_slice(&[second.value().clone(), Value::from("state")]),
        ))
        .unwrap();
        let click = |value: &Value| {
            let selection = selected(value);
            let GraphicsReceiverKind::AppControl { slot, .. } = selection.receiver().kind() else {
                panic!("expected a live app child");
            };
            let scene = {
                let guard = registry();
                selection.validate(&guard).unwrap().scene_lease.clone()
            };
            request_activation(selection.figure_receiver(), &scene, slot).unwrap()
        };
        assert!(click(inactive.value()).is_none());
        let assign = |tab: &Value| {
            futures::executor::block_on(set(
                Some(&runtime),
                &selected(group.value()),
                FunctionArgumentView::from_slice(&[Value::from("SelectedTab"), tab.clone()]),
                "set",
            ))
        };
        let before_tab_callback = executions.get();
        assert!(assign(parent.value()).is_err());
        assign(second.value()).unwrap();
        assert!(selected(&selected_tab())
            .receiver()
            .shares_lease(selected(second.value()).receiver()));
        assert_eq!(
            executions.get(),
            before_tab_callback,
            "assigning SelectedTab is silent"
        );
        assert!(
            click(second.value()).is_none(),
            "the active header fires no change"
        );
        let activation = click(first.value()).unwrap();
        futures::executor::block_on(queue.process()).unwrap();
        assert_eq!(
            futures::executor::block_on(activation),
            Ok(GraphicsCallbackResult::Completed)
        );
        assert_eq!(executions.get(), before_tab_callback + 1);
        assert!(selected(&selected_tab())
            .receiver()
            .shares_lease(selected(first.value()).receiver()));
        assert!(futures::executor::block_on(try_delete(Some(&runtime), first.value())).unwrap());
        assert!(selected(&selected_tab())
            .receiver()
            .shares_lease(selected(second.value()).receiver()));
        assert_eq!(
            executions.get(),
            before_tab_callback + 2,
            "only DeleteFcn runs; selecting the fallback tab does not simulate input"
        );
        let group_receiver = selected(group.value()).receiver().clone();
        let second_receiver = selected(second.value()).receiver().clone();
        let child_receiver = selected(inactive.value()).receiver().clone();
        assert!(futures::executor::block_on(try_delete(Some(&runtime), group.value())).unwrap());
        assert_eq!(executions.get(), before_tab_callback + 4);
        assert!(!graphics_receiver_valid(&group_receiver));
        assert!(!graphics_receiver_valid(&second_receiver));
        assert!(!graphics_receiver_valid(&child_receiver));
        assert!(graphics_receiver_valid(selected(parent.value()).receiver()));

        #[cfg(all(feature = "app-ui", feature = "gui", not(target_arch = "wasm32")))]
        let make_grid = {
            for name in [
                "uigridlayout",
                "uipanel",
                "uibuttongroup",
                "uitabgroup",
                "uitab",
            ] {
                assert!(!crate::builtin::runtime_builtin_bindings_by_name(name).is_empty());
                assert!(!runtime.admits_app_controls(name));
            }
            host.select_menu_owner(&runtime);
            assert!(runtime.admits_app_controls("uigridlayout"));
            let before = host.presented_scene_count();
            assert!(futures::executor::block_on(
                crate::call_builtin_async_with_outputs_in_context(
                    &runtime,
                    "uigridlayout",
                    std::slice::from_ref(parent.value()),
                    2,
                )
            )
            .is_err());
            assert_eq!(host.presented_scene_count(), before);
            |args: &[Value]| {
                futures::executor::block_on(crate::call_builtin_async_with_outputs_in_context(
                    &runtime,
                    "uigridlayout",
                    args,
                    1,
                ))
            }
        };
        #[cfg(not(all(feature = "app-ui", feature = "gui", not(target_arch = "wasm32"))))]
        let make_grid = |args: &[Value]| {
            futures::executor::block_on(create_grid_layout(
                &runtime,
                FunctionArgumentView::from_slice(args),
            ))
        };
        let grid = make_grid(&[
            Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap()),
            Value::from("Parent"),
            parent.value().clone(),
            Value::from("RowHeight"),
            Value::Num(22.0),
        ])
        .unwrap();
        let grid_background = || {
            read(
                Some(&runtime),
                &selected(grid.value()),
                Some("BackgroundColor"),
                "test",
            )
            .unwrap()
        };
        let set_theme = |mode: &str| {
            futures::executor::block_on(
                super::super::super::properties::set_receiver_properties_with_runtime(
                    Some(&runtime),
                    parent.value(),
                    FunctionArgumentView::from_slice(&[Value::from("Theme"), Value::from(mode)]),
                    "set",
                ),
            )
            .unwrap();
        };
        for (name, mode) in [
            ("light", runmat_plot::styling::FigureThemeMode::Light),
            ("dark", runmat_plot::styling::FigureThemeMode::Dark),
        ] {
            set_theme(name);
            let expected = current_plot_theme_config()
                .for_figure(mode)
                .container_background_srgb()
                .map(|channel| f64::from(channel) / 255.0);
            assert_eq!(grid_background(), color(Some(expected), "test").unwrap());
        }
        let explicit = Value::Tensor(Tensor::new(vec![0.25, 0.5, 0.75], vec![1, 3]).unwrap());
        futures::executor::block_on(set(
            Some(&runtime),
            &selected(grid.value()),
            FunctionArgumentView::from_slice(&[Value::from("BackgroundColor"), explicit.clone()]),
            "test",
        ))
        .unwrap();
        set_theme("light");
        assert_eq!(grid_background(), explicit);

        let next_label = || {
            futures::executor::block_on(create_label(
                &runtime,
                FunctionArgumentView::from_slice(std::slice::from_ref(grid.value())),
            ))
            .unwrap()
        };
        let left = next_label();
        let right = next_label();
        let below = next_label();
        let label_color = |label: &RootedValue| {
            read(
                Some(&runtime),
                &selected(label.value()),
                Some("FontColor"),
                "get",
            )
            .unwrap()
        };
        let literal_label_color = color(Some([0.25, 0.5, 0.75]), "test").unwrap();
        futures::executor::block_on(set(
            Some(&runtime),
            &selected(right.value()),
            FunctionArgumentView::from_slice(&[
                Value::from("FontColor"),
                literal_label_color.clone(),
            ]),
            "set",
        ))
        .unwrap();
        for (name, mode) in [
            ("dark", runmat_plot::styling::FigureThemeMode::Dark),
            ("light", runmat_plot::styling::FigureThemeMode::Light),
        ] {
            set_theme(name);
            let expected = current_plot_theme_config()
                .for_figure(mode)
                .text_srgb()
                .map(|channel| f64::from(channel) / 255.0);
            assert_eq!(label_color(&left), color(Some(expected), "test").unwrap());
            assert_eq!(label_color(&right), literal_label_color);
        }
        let fake_position = Value::Tensor(Tensor::new(vec![1.0; 4], vec![1, 4]).unwrap());
        assert!(futures::executor::block_on(set(
            Some(&runtime),
            &selected(left.value()),
            FunctionArgumentView::from_slice(&[Value::from("InnerPosition"), fake_position]),
            "test",
        ))
        .is_err());
        assert!(
            read(
                Some(&runtime),
                &selected(left.value()),
                Some("InnerPosition"),
                "test"
            )
            .is_err(),
            "a unit-only fixture cannot provide measured geometry"
        );
        let cell = |control: &RootedValue| grid_layout_cell(&runtime, control.value()).unwrap();
        assert_eq!((cell(&left).row, cell(&left).column), ([1, 1], [1, 1]));
        assert_eq!((cell(&right).row, cell(&right).column), ([1, 1], [2, 2]));
        assert_eq!((cell(&below).row, cell(&below).column), ([2, 2], [1, 1]));
        let row_count = || {
            let Value::Cell(tracks) = read(
                Some(&runtime),
                &selected(grid.value()),
                Some("RowHeight"),
                "test",
            )
            .unwrap() else {
                panic!("expected cell track property");
            };
            tracks.data().len()
        };
        let shrink = || {
            futures::executor::block_on(set(
                Some(&runtime),
                &selected(grid.value()),
                FunctionArgumentView::from_slice(&[Value::from("RowHeight"), Value::Num(35.0)]),
                "set",
            ))
            .unwrap()
        };
        shrink();
        assert_eq!(row_count(), 2, "the occupied second row remains");
        assert!(futures::executor::block_on(assign_grid_layout_axes(
            &runtime,
            below.value(),
            Some(&Value::Num(3.0)),
            None,
        ))
        .is_err());
        assert_eq!(cell(&below).row, [2, 2]);
        futures::executor::block_on(assign_grid_layout_axes(
            &runtime,
            below.value(),
            Some(&Value::Num(1.0)),
            Some(&Value::Tensor(
                Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap(),
            )),
        ))
        .unwrap();
        assert_eq!((cell(&below).row, cell(&below).column), ([1, 1], [1, 2]));
        shrink();
        assert_eq!(row_count(), 1);
        assert!(read(
            Some(&runtime),
            &selected(left.value()),
            Some("Position"),
            "test"
        )
        .is_err());
        futures::executor::block_on(set(
            Some(&runtime),
            &selected(grid.value()),
            FunctionArgumentView::from_slice(&[Value::from("RowHeight"), Value::from("fit")]),
            "set",
        ))
        .unwrap();
        let fitted = read(
            Some(&runtime),
            &selected(grid.value()),
            Some("RowHeight"),
            "test",
        )
        .unwrap();
        let Value::Cell(fitted) = fitted else {
            panic!("expected cell track property");
        };
        assert_eq!(
            fitted.data(),
            &[Value::CharArray(runmat_value::CharArray::new_row("fit"))]
        );
        let nested_grid = make_grid(std::slice::from_ref(grid.value())).unwrap();
        assert_eq!(cell(&nested_grid).row, [2, 2]);
        futures::executor::block_on(assign_grid_layout_axes(
            &runtime,
            nested_grid.value(),
            Some(&Value::Num(1.0)),
            None,
        ))
        .unwrap();
        assert_eq!(cell(&nested_grid).row, [1, 1]);
        use crate::object::resolve::{load_member_with_context, store_member_traced_in_context};
        use crate::sequence::destination::{
            AssignmentStepSpec, SequenceDestinationBuilder, SequenceEndpointSpec,
        };
        let member = |base: &Value, field: &str| {
            futures::executor::block_on(load_member_with_context(
                Some(&runtime),
                base.clone(),
                field.into(),
                false,
                None,
            ))
        };
        // A GridLayout Children permutation changes stack order, not cell
        // assignments. Nested descendants and hidden children retain their
        // exact ownership; host refusal leaves the original scene in place.
        {
            use crate::execution::object_array::{Class, ObjectArrayConstruction};
            let descendant = futures::executor::block_on(create_label(
                &runtime,
                FunctionArgumentView::from_slice(std::slice::from_ref(nested_grid.value())),
            ))
            .unwrap();
            let assign = |children: &Value| {
                futures::executor::block_on(store_member_traced_in_context(
                    &runtime,
                    grid.value().clone(),
                    "Children".into(),
                    children.clone(),
                    None,
                ))
            };
            let make_children = |values: [&Value; 3]| {
                let family = runmat_value::BuiltinObjectArrayFamily::GraphicsHandle;
                let class = family
                    .common_class(values.iter().copied().map(Some))
                    .unwrap();
                let mut builder = ObjectArrayConstruction::with_capacity(
                    Some(&runtime),
                    Class::BuiltinFamily(family, class),
                    values.len(),
                    &[values.len(), 1],
                    0,
                    false,
                )
                .unwrap();
                for value in values {
                    builder.push(value.clone()).unwrap();
                }
                builder.finish().unwrap()
            };
            let hidden = |visibility: &str| {
                futures::executor::block_on(set(
                    Some(&runtime),
                    &selected(below.value()),
                    FunctionArgumentView::from_slice(&[
                        Value::from("HandleVisibility"),
                        Value::from(visibility),
                    ]),
                    "set",
                ))
                .unwrap();
            };
            hidden("off");
            let before = member(grid.value(), "Children").unwrap();
            let good = make_children([left.value(), nested_grid.value(), right.value()]);
            let duplicate = make_children([left.value(), nested_grid.value(), left.value()]);
            let unrelated = make_children([left.value(), nested_grid.value(), descendant.value()]);
            let hidden_input = make_children([left.value(), nested_grid.value(), below.value()]);
            let presented = host.presented_scene_count();
            assign(before.value()).unwrap();
            assert!(assign(duplicate.value()).is_err());
            assert!(assign(unrelated.value()).is_err());
            assert!(assign(hidden_input.value()).is_err());
            host.refuse_scene_updates(true);
            assert!(assign(good.value()).is_err());
            host.refuse_scene_updates(false);
            assert_eq!(host.presented_scene_count(), presented);
            assert_eq!(
                member(grid.value(), "Children").unwrap().value(),
                before.value()
            );
            let cells = [
                cell(&left),
                cell(&right),
                cell(&below),
                cell(&nested_grid),
                cell(&descendant),
            ];
            assign(good.value()).unwrap();
            assert_eq!(host.presented_scene_count(), presented + 1);
            assert_eq!(
                member(grid.value(), "Children").unwrap().value(),
                good.value()
            );
            assert_eq!(
                [
                    cell(&left),
                    cell(&right),
                    cell(&below),
                    cell(&nested_grid),
                    cell(&descendant),
                ],
                cells
            );
            assert_eq!(
                member(nested_grid.value(), "Children").unwrap().value(),
                descendant.value()
            );
            hidden("on");
            assert!(
                matches!(member(grid.value(), "Children").unwrap().value(), Value::ObjectArray(array)
                if array.data() == [
                    left.value().clone(), below.value().clone(), nested_grid.value().clone(),
                    right.value().clone()
                ])
            );

            let group = futures::executor::block_on(create_button_group(
                &runtime,
                FunctionArgumentView::from_slice(std::slice::from_ref(parent.value())),
            ))
            .unwrap();
            let before_lifecycle = executions.get();
            let callback = || Value::CharArray(runmat_value::CharArray::new_row("42"));
            let grouped = make_grid(&[
                group.value().clone(),
                Value::Tensor(Tensor::new(vec![1.0, 3.0], vec![1, 2]).unwrap()),
                Value::from("UserData"),
                Value::Num(53.0),
                Value::from("CreateFcn"),
                callback(),
                Value::from("DeleteFcn"),
                callback(),
                Value::from("Scrollable"),
                Value::from("off"),
            ])
            .unwrap();
            assert_eq!(executions.get(), before_lifecycle + 1);
            assert_eq!(
                member(grouped.value(), "BeingDeleted").unwrap().value(),
                &Value::Bool(false)
            );
            assert_eq!(
                member(grouped.value(), "Parent").unwrap().value(),
                group.value()
            );
            assert_eq!(
                member(grouped.value(), "UserData").unwrap().value(),
                &Value::Num(53.0)
            );
            assert_eq!(
                member(grouped.value(), "Scrollable").unwrap().value(),
                &Value::Bool(false)
            );
            assert!(futures::executor::block_on(store_member_traced_in_context(
                &runtime,
                grouped.value().clone(),
                "Scrollable".into(),
                Value::Bool(true),
                None,
            ))
            .is_err());
            #[cfg(all(
                feature = "menu-qualification",
                feature = "gui",
                not(target_arch = "wasm32")
            ))]
            {
                let scroll = |location: &[Value]| {
                    let args = [std::slice::from_ref(grouped.value()), location].concat();
                    futures::executor::block_on(grid_scroll::dispatch(
                        &runtime,
                        FunctionArgumentView::from_slice(&args),
                    ))
                    .unwrap_err()
                    .to_string()
                };
                for location in [
                    vec![Value::from("left")],
                    vec![Value::from("right"), Value::from("bottom")],
                    vec![Value::from("bottom"), Value::from("right")],
                    vec![Value::Num(100.0), Value::Num(-30.0)],
                    vec![Value::Tensor(
                        Tensor::new(vec![100.0, -30.0], vec![1, 2]).unwrap(),
                    )],
                ] {
                    assert!(scroll(&location).contains("Scrollable on"));
                }
                assert!(
                    scroll(&[Value::from("top"), Value::from("bottom")]).contains("one horizontal")
                );
                assert!(scroll(&[Value::Num(-5.0), Value::Num(2.0)]).contains("nonnegative x"));
                assert!(scroll(&[Value::Tensor(
                    Tensor::new(vec![100.0, -30.0], vec![2, 1]).unwrap()
                )])
                .contains("vector shape"));
            }
            let move_parent = |control: &Value, to: &Value| {
                futures::executor::block_on(store_member_traced_in_context(
                    &runtime,
                    control.clone(),
                    "Parent".into(),
                    to.clone(),
                    None,
                ))
            };
            let nested = selected(nested_grid.value());
            let nested_options = member(nested_grid.value(), "Layout").unwrap();
            assert!(move_parent(grid.value(), nested_grid.value()).is_err());
            assert!(move_parent(nested_grid.value(), nested_grid.value()).is_err());
            host.refuse_scene_updates(true);
            assert!(move_parent(nested_grid.value(), grouped.value()).is_err());
            host.refuse_scene_updates(false);
            assert!(nested.ensure_current().is_ok());

            let policy = Rc::new(CancelReparentPolicy::default());
            let invocation = runtime
                .clone()
                .with_cancellation_token(policy.source.token())
                .with_service_ports(
                    runtime
                        .service_ports()
                        .clone()
                        .with_parallel(policy.clone()),
                );
            let before_cancel = host.presented_scene_count();
            host.reparent_policy.replace(Some(policy.clone()));
            let error = futures::executor::block_on(store_member_traced_in_context(
                &invocation,
                nested_grid.value().clone(),
                "Parent".into(),
                group.value().clone(),
                None,
            ))
            .expect_err("the last host policy check cannot publish after cancelling");
            assert!(
                policy.fired.get(),
                "the final allocation policy callback ran"
            );
            assert!(error
                .identifier()
                .is_some_and(|id| id.contains("Cancelled")));
            assert_eq!(host.presented_scene_count(), before_cancel);
            assert!(nested.ensure_current().is_ok());
            assert_eq!(
                member(nested_grid.value(), "Parent").unwrap().value(),
                grid.value()
            );
            assert_eq!(
                member(nested_grid.value(), "Layout").unwrap().value(),
                nested_options.value()
            );
            assert_eq!(cell(&descendant), cells[4]);

            move_parent(nested_grid.value(), grouped.value()).unwrap();
            assert_eq!(
                member(nested_grid.value(), "Parent").unwrap().value(),
                grouped.value()
            );
            assert!(selected(nested_grid.value())
                .receiver()
                .shares_lease(nested.receiver()));
            assert!(member(nested_options.value(), "Row").is_err());
            assert_eq!(
                member(descendant.value(), "Parent").unwrap().value(),
                nested_grid.value()
            );
            assert_eq!(cell(&descendant), cells[4]);
            move_parent(nested_grid.value(), grid.value()).unwrap();
            assert!(
                futures::executor::block_on(try_delete(Some(&runtime), group.value())).unwrap()
            );
            assert_eq!(executions.get(), before_lifecycle + 2);
            assert!(graphics_receiver_valid(
                selected(nested_grid.value()).receiver()
            ));
            assert!(
                futures::executor::block_on(try_delete(Some(&runtime), descendant.value()))
                    .unwrap()
            );
        }
        let options = member(left.value(), "Layout").unwrap();
        let Value::HandleObject(handle) = options.value() else {
            panic!("expected live grid layout options");
        };
        assert_eq!(
            handle.class_name,
            runmat_types::standard::UI_GRID_LAYOUT_OPTIONS
        );
        assert_eq!(
            member(left.value(), "Layout").unwrap().value(),
            options.value()
        );
        assert_eq!(
            member(options.value(), "Row").unwrap().value(),
            &Value::Num(1.0)
        );
        let ordinary_layout = member(grid.value(), "Layout").unwrap();
        assert!(
            matches!(ordinary_layout.value(), Value::ObjectArray(array) if
            array.is_empty() && array.class_name().is(runmat_types::standard::UI_LAYOUT_OPTIONS))
        );

        let mut path = SequenceDestinationBuilder::new_in_context(&runtime, left.value()).unwrap();
        futures::executor::block_on(path.push_step_in_context(
            &runtime,
            AssignmentStepSpec::Member("Layout".into()),
            None,
        ))
        .unwrap();
        let prepared = futures::executor::block_on(
            path.finish_in_context(&runtime, SequenceEndpointSpec::Member("Column".into())),
        )
        .unwrap();
        let span = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap());
        futures::executor::block_on(prepared.assign_fixed_in_context(
            &runtime,
            left.value().clone(),
            span.clone(),
            None,
        ))
        .unwrap();
        assert_eq!(member(options.value(), "Column").unwrap().value(), &span);
        assert_eq!(cell(&left).column, [1, 2]);
        futures::executor::block_on(store_member_traced_in_context(
            &runtime,
            options.value().clone(),
            "Row".into(),
            Value::Num(2.0),
            None,
        ))
        .unwrap();
        assert_eq!(cell(&left).row, [2, 2]);
        assert_eq!(
            member(options.value(), "Row").unwrap().value(),
            &Value::Num(2.0)
        );
        assert!(futures::executor::block_on(store_member_traced_in_context(
            &runtime,
            right.value().clone(),
            "Layout".into(),
            options.value().clone(),
            None,
        ))
        .is_err());
        let foreign_runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        assert!(futures::executor::block_on(load_member_with_context(
            Some(&foreign_runtime),
            options.value().clone(),
            "Row".into(),
            false,
            None,
        ))
        .is_err());
        let assign_parent = |destination: &Value| {
            futures::executor::block_on(store_member_traced_in_context(
                &runtime,
                left.value().clone(),
                "Parent".into(),
                destination.clone(),
                None,
            ))
        };
        let live_panel = panel(parent.value(), "Reparent target");
        let original_label = selected(left.value());
        let before_move = host.presented.get();
        assign_parent(grid.value()).unwrap();
        assert_eq!(host.presented.get(), before_move);
        assert_eq!(
            member(left.value(), "Layout").unwrap().value(),
            options.value()
        );
        host.refuse.set(true);
        assert!(assign_parent(nested_grid.value()).is_err());
        host.refuse.set(false);
        assert!(original_label.ensure_current().is_ok());
        assert_eq!(
            member(left.value(), "Layout").unwrap().value(),
            options.value()
        );
        assert_eq!(
            member(options.value(), "Row").unwrap().value(),
            &Value::Num(2.0)
        );
        let foreign_figure =
            futures::executor::block_on(crate::builtins::plotting::uifigure::uifigure_builtin(
                Some(runtime.clone()),
                crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
            ))
            .unwrap();
        assert!(assign_parent(foreign_figure.value()).is_err());
        assert!(original_label.ensure_current().is_ok());

        assign_parent(nested_grid.value()).unwrap();
        assert_eq!(host.presented.get(), before_move + 1);
        let moved = selected(left.value());
        assert!(moved.receiver().shares_lease(original_label.receiver()));
        assert!(selected(member(left.value(), "Parent").unwrap().value())
            .receiver()
            .shares_lease(selected(nested_grid.value()).receiver()));
        let moved_options = member(left.value(), "Layout").unwrap();
        assert_ne!(moved_options.value(), options.value());
        assert!(member(options.value(), "Row").is_err());
        assert_eq!((cell(&left).row, cell(&left).column), ([1, 1], [1, 1]));

        assert!(
            assign_parent(right.value()).is_err(),
            "a label cannot be a parent"
        );
        assert_eq!(
            assign_parent(inner.value()).unwrap_err().identifier(),
            Some("RunMat:graphics:ReceiverRetired"),
            "the earlier subtree deletion retires the inner panel"
        );
        assign_parent(live_panel.value()).unwrap();
        assert_eq!(host.presented.get(), before_move + 2);
        assert!(selected(left.value())
            .receiver()
            .shares_lease(original_label.receiver()));
        assert!(selected(member(left.value(), "Parent").unwrap().value())
            .receiver()
            .shares_lease(selected(live_panel.value()).receiver()));
        assert!(matches!(
            member(left.value(), "Layout").unwrap().value(),
            Value::ObjectArray(array) if array.is_empty()
                && array.class_name().is(runmat_types::standard::UI_LAYOUT_OPTIONS)
        ));
        assert!(member(moved_options.value(), "Column").is_err());
        let nested_receiver = selected(right.value()).receiver().clone();
        assert!(futures::executor::block_on(try_delete(Some(&runtime), grid.value())).unwrap());
        assert!(!graphics_receiver_valid(&nested_receiver));
        assert!(member(options.value(), "Row").is_err());
        assert!(assign_parent(nested_grid.value()).is_err());
        assert!(graphics_receiver_valid(original_label.receiver()));

        // The no-parent form creates and presents the Figure with its
        // fully configured grid. Nothing becomes current on invalid input
        // or refusal, even when the session already owns another Figure.
        reset_recent_figures();
        let previous = current_figure_handle();
        let before = registry().figures.len();
        let admissions = host.fresh_admissions.get();
        let create_fresh_grid = |dimensions: [f64; 2]| {
            let args = [
                Value::Tensor(Tensor::new(dimensions.to_vec(), vec![1, 2]).unwrap()),
                Value::from("RowSpacing"),
                Value::Num(7.0),
            ];
            make_grid(&args)
        };
        assert!(create_fresh_grid([0.0, 3.0]).is_err());
        assert_eq!(host.fresh_admissions.get(), admissions);
        host.refuse.set(true);
        assert!(create_fresh_grid([2.0, 3.0]).is_err());
        host.refuse.set(false);
        assert_eq!(current_figure_handle(), previous);
        assert_eq!(registry().figures.len(), before);
        assert!(take_recent_figures().is_empty());

        let fresh = create_fresh_grid([2.0, 3.0]).unwrap();
        let fresh = selected(fresh.value());
        assert_ne!(fresh.figure_handle(), previous);
        assert_eq!(current_figure_handle(), fresh.figure_handle());
        assert_eq!(take_recent_figures(), vec![fresh.figure_handle()]);
        assert_eq!(host.fresh_admissions.get(), admissions + 2);
        let rendered = clone_figure(fresh.figure_handle()).unwrap();
        let frames = rendered.app_control_frames();
        let spec = frames[0].grid.as_ref().unwrap();
        assert_eq!((spec.rows.len(), spec.columns.len()), (2, 3));
        assert_eq!(spec.row_spacing, 7.0);
        assert!(frames[0].parent_slot.is_none());
        close_figure_receiver("test", fresh.figure_receiver()).unwrap();

        let default_grid = make_grid(&[]).unwrap();
        let default = selected(default_grid.value());
        let default_figure = clone_figure(default.figure_handle()).unwrap();
        let spec = default_figure.app_control_frames()[0]
            .grid
            .as_ref()
            .unwrap();
        assert_eq!(
            spec.rows,
            vec![runmat_plot::plots::app_grid::GridTrack::Weighted(1.0); 2]
        );
        assert_eq!(spec.rows, spec.columns);
        assert_eq!(default_figure.kind(), FigureKind::Ui);
        close_figure_receiver("test", default.figure_receiver()).unwrap();

        let ordinary = Value::Num(
            crate::builtins::plotting::figure::figure_builtin(
                Some(runtime.clone()),
                crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
            )
            .unwrap(),
        );
        let ordinary_handle = current_figure_handle();
        let ordinary_grid = make_grid(std::slice::from_ref(&ordinary)).unwrap();
        let ordinary_grid = selected(ordinary_grid.value());
        assert_eq!(ordinary_grid.figure_handle(), ordinary_handle);
        assert_eq!(
            clone_figure(ordinary_handle).unwrap().kind(),
            FigureKind::Plot
        );
        close_figure(Some(ordinary_handle)).unwrap();

        // With no available parent, present a complete ordinary Figure once.
        reset_plot_state();
        let origin = current_figure_handle();
        let paints = host.first_app_frames.get();
        host.refuse.set(true);
        assert!(make_tab(&[]).is_err());
        host.refuse.set(false);
        assert!(registry().figures.is_empty());
        assert!(take_recent_figures().is_empty());
        host.pending_frame.set(true);
        let abandoned = {
            let mut pending =
                std::pin::pin!(create_tab(&runtime, FunctionArgumentView::from_slice(&[])));
            let mut context = Context::from_waker(futures::task::noop_waker_ref());
            assert!(pending.as_mut().poll(&mut context).is_pending());
            let receiver = host.last_receiver.borrow().clone().unwrap();
            let GraphicsReceiverKind::Figure { figure } = receiver.kind() else {
                panic!("fresh host request must select its Figure");
            };
            let figure = clone_figure(FigureHandle::from(figure)).unwrap();
            assert_eq!(figure.kind(), FigureKind::Plot);
            assert_eq!(figure.app_control_frames().len(), 2);
            assert_eq!(current_figure_handle(), origin);
            assert!(take_recent_figures().is_empty());
            receiver
        };
        host.pending_frame.set(false);
        assert!(!graphics_receiver_valid(&abandoned));
        assert!(registry().figures.is_empty());
        let initial_group = tab_group(&runtime, &[]).unwrap();
        let initial_group = selected(initial_group.value());
        assert_eq!(current_figure_handle(), initial_group.figure_handle());
        assert_eq!(take_recent_figures(), vec![initial_group.figure_handle()]);
        let plot = clone_figure(initial_group.figure_handle()).unwrap();
        assert_eq!(plot.kind(), FigureKind::Plot);
        assert_eq!(plot.app_control_frames().len(), 1);
        close_figure_receiver("test", initial_group.figure_receiver()).unwrap();
        assert_eq!(take_recent_figures(), vec![initial_group.figure_handle()]);
        let new_tab = make_tab(&[Value::from("Title"), Value::from("Results")]).unwrap();
        let tab = selected(new_tab.value());
        let plot = clone_figure(tab.figure_handle()).unwrap();
        assert_eq!(plot.kind(), FigureKind::Plot);
        let [group, child] = plot.app_control_frames() else {
            panic!("first scene must include both the group and tab");
        };
        assert_eq!(group.kind.selected_tab(), Some(child.slot));
        assert_eq!(child.parent_slot, Some(group.slot));
        assert_eq!(child.text, "Results");
        assert_eq!(take_recent_figures(), vec![tab.figure_handle()]);
        assert_eq!(host.first_app_frames.get(), paints + 3);
        close_figure_receiver("test", tab.figure_receiver()).unwrap();
        assert_eq!(take_recent_figures(), vec![tab.figure_handle()]);

        let button = |args: &[Value]| {
            futures::executor::block_on(create_button(
                &runtime,
                FunctionArgumentView::from_slice(args),
            ))
        };
        let before = registry().figures.len();
        let paints = host.first_app_frames.get();
        assert!(button(&[Value::from("invalid style")]).is_err());
        assert!(button(&[
            Value::from("state"),
            Value::from("Value"),
            Value::from("on"),
        ])
        .is_err());
        assert!(button(&[
            Value::from("state"),
            Value::from("ButtonPushedFcn"),
            Value::from("42"),
        ])
        .is_err());
        assert_eq!(host.first_app_frames.get(), paints);
        host.refuse.set(true);
        assert!(button(&[Value::from("state")]).is_err());
        host.refuse.set(false);
        assert_eq!(registry().figures.len(), before);
        assert!(take_recent_figures().is_empty());
        let push = button(&[]).unwrap();
        let push = selected(push.value());
        let figure = clone_figure(push.figure_handle()).unwrap();
        assert_eq!(figure.kind(), FigureKind::Ui);
        let [frame] = figure.app_control_frames() else {
            panic!("the first scene must contain the push button");
        };
        assert_eq!(frame.kind, AppControlKind::PushButton);
        assert_eq!(take_recent_figures(), vec![push.figure_handle()]);
        assert_eq!(host.first_app_frames.get(), paints + 1);
        close_figure_receiver("test", push.figure_receiver()).unwrap();
        assert_eq!(take_recent_figures(), vec![push.figure_handle()]);

        let number = crate::builtins::plotting::figure::figure_builtin(
            Some(runtime.clone()),
            crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
        )
        .unwrap();
        let current = current_figure_handle();
        let state_button = button(&[
            Value::from("state"),
            Value::from("Parent"),
            Value::Num(number),
            Value::from("Value"),
            Value::Bool(true),
        ])
        .unwrap();
        let state_button = selected(state_button.value());
        assert_eq!(state_button.figure_handle(), current);
        assert_eq!(
            read(Some(&runtime), &state_button, Some("Value"), "test").unwrap(),
            Value::Bool(true)
        );
        assert_eq!(clone_figure(current).unwrap().kind(), FigureKind::Plot);
        close_figure_receiver("test", state_button.figure_receiver()).unwrap();

        reset_plot_state();
        let previous = current_figure_handle();
        let requests = lazy_surface.requests.get();
        let committed = lazy_surface.committed.get();
        let paints = host.first_app_frames.get();
        let explicit = |values: &[Value]| {
            let args =
                crate::call::BuiltinArguments::from_borrowed(values, Some(&runtime)).unwrap();
            crate::builtins::plotting::uifigure::uifigure_builtin(Some(runtime.clone()), args)
        };
        host.mount_explicit.set(true);
        let hidden =
            futures::executor::block_on(explicit(&[Value::from("Visible"), Value::from("off")]))
                .unwrap();
        assert_eq!(lazy_surface.requests.get(), requests);
        assert_eq!(host.first_app_frames.get(), paints);
        let hidden = selected(hidden.value());
        assert_eq!(take_recent_figures(), vec![hidden.figure_handle()]);
        close_figure_receiver("test", hidden.figure_receiver()).unwrap();
        assert_eq!(take_recent_figures(), vec![hidden.figure_handle()]);
        host.pending_frame.set(true);
        let receiver = {
            let mut opening = std::pin::pin!(explicit(&[]));
            let mut cx = Context::from_waker(futures::task::noop_waker_ref());
            assert!(opening.as_mut().poll(&mut cx).is_pending());
            assert_eq!(current_figure_handle(), previous);
            assert!(take_recent_figures().is_empty());
            host.last_receiver.borrow().clone().unwrap()
        };
        assert!(!graphics_receiver_valid(&receiver));
        assert_eq!(lazy_surface.committed.get(), committed);
        host.pending_frame.set(false);
        let visible_value =
            futures::executor::block_on(explicit(&[Value::from("Name"), Value::from("Owned")]))
                .unwrap();
        let visible = selected(visible_value.value());
        assert_eq!(current_figure_handle(), visible.figure_handle());
        assert_eq!(take_recent_figures(), vec![visible.figure_handle()]);
        assert_eq!(lazy_surface.requests.get(), requests + 2);
        assert_eq!(lazy_surface.committed.get(), committed + 1);
        let context_menu = futures::executor::block_on(super::super::app_menu::construct(
            &runtime,
            super::super::app_menu::Role::Context,
            FunctionArgumentView::from_slice(std::slice::from_ref(visible_value.value())),
        ))
        .expect("a mounted explicit app Figure retains its foreground menu owner");
        let menu = selected(context_menu.value());
        assert!(menu
            .figure_receiver()
            .shares_lease(visible.figure_receiver()));
        let other = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let guard = registry();
        assert!(
            super::super::app_menu::owned_figure(&guard, &other, &menu, "uicontextmenu").is_err()
        );
        drop(guard);
        close_figure_receiver("test", visible.figure_receiver()).unwrap();

        // The real app activation path toggles its value before running the
        // callback. If the callback closes the Figure, no renderer successor
        // may be published, but its original input receipt must still settle.
        let figure = futures::executor::block_on(explicit(&[])).unwrap();
        let button = button(&[
            Value::from("state"),
            Value::from("Parent"),
            figure.value().clone(),
            Value::from("ValueChangedFcn"),
            Value::from("close(gcf)"),
        ])
        .unwrap();
        let button = selected(button.value());
        let GraphicsReceiverKind::AppControl { slot, .. } = button.receiver().kind() else {
            panic!("expected selected state button");
        };
        let figure_receiver = button.figure_receiver().clone();
        *close_on_callback.borrow_mut() = Some(figure_receiver.clone());
        let frame_count = host.presented.get();
        let figure_wait = super::super::receiver_wait::wait_for_captured_figure(
            &runtime,
            figure_receiver.clone(),
            super::super::receiver_wait::FigureWaitCondition::Close,
        );
        let mut ticket = None;
        let outcome =
            futures::executor::block_on(queue.drive_execution_with_host_input(&runtime, |_| {
                ticket = Some(
                    request_activation(&figure_receiver, button.scene_lease(), slot)
                        .unwrap()
                        .unwrap(),
                );
                figure_wait
            }))
            .unwrap();
        assert_eq!(outcome.unwrap(), FigureWaitOutcome::Retired);
        assert_eq!(
            futures::executor::block_on(ticket.unwrap()),
            Ok(GraphicsCallbackResult::Completed)
        );
        assert_eq!(host.presented.get(), frame_count);
        assert!(!graphics_receiver_valid(&figure_receiver));
        assert!(!graphics_receiver_valid(button.receiver()));
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        assert!(host
            .retired
            .borrow()
            .as_ref()
            .is_some_and(|retired| retired.shares_lease(&figure_receiver)));

        #[cfg(all(feature = "app-ui", feature = "gui", not(target_arch = "wasm32")))]
        {
            let figure = futures::executor::block_on(explicit(&[])).unwrap();
            let call = |name: &str, args: &[Value]| {
                futures::executor::block_on(crate::call_builtin_async_with_outputs_in_context(
                    &runtime, name, args, 1,
                ))
            };
            let panel = call("uipanel", &[Value::from("Parent"), figure.value().clone()]).unwrap();
            let group = call("uibuttongroup", std::slice::from_ref(figure.value())).unwrap();
            let tab_group = call("uitabgroup", std::slice::from_ref(figure.value())).unwrap();
            let tab = call("uitab", std::slice::from_ref(tab_group.value())).unwrap();
            let outer = call("uigridlayout", std::slice::from_ref(figure.value())).unwrap();
            let owner = selected(figure.value());
            for parent in [panel.value(), group.value(), tab.value(), outer.value()] {
                let grid = call("uigridlayout", std::slice::from_ref(parent)).unwrap();
                let selection = selected(grid.value());
                assert!(selection
                    .figure_receiver()
                    .shares_lease(owner.figure_receiver()));
                let exact_parent =
                    read(Some(&runtime), &selection, Some("Parent"), "test").unwrap();
                assert!(selected(&exact_parent)
                    .receiver()
                    .shares_lease(selected(parent).receiver()));
            }
            let before = host.presented_scene_count();
            assert!(call("uigridlayout", std::slice::from_ref(tab_group.value())).is_err());
            assert!(call(
                "uipanel",
                &[
                    figure.value().clone(),
                    Value::from("Parent"),
                    figure.value().clone(),
                ]
            )
            .is_err());
            assert_eq!(host.presented_scene_count(), before);
            close_figure_receiver("test", owner.figure_receiver()).unwrap();
            assert!(call("uigridlayout", std::slice::from_ref(panel.value())).is_err());
            assert_eq!(host.presented_scene_count(), before);
        }
    });
}

#[test]
fn selected_app_clear_preserves_protected_subtree_until_reset() {
    let _registry = lock_plot_test_registry();
    runmat_gc::gc_test_context(|| {
        reset_plot_state();
        let _clean_exit = crate::builtins::plotting::state::ResetPlotStateOnDrop;
        let host = Rc::new(Host::default());
        let deletions = Rc::new(Cell::new(0));
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default()
                        .with_graphics_presentation(host.clone())
                        .with_source_evaluation(Rc::new(EvaluateCallback {
                            calls: deletions.clone(),
                            close: Rc::new(RefCell::new(None)),
                        })),
                );
        let _scope = runtime.enter();
        let args = |values: &[Value]| {
            crate::call::BuiltinArguments::from_borrowed(values, Some(&runtime)).unwrap()
        };
        let position = [20.0, 30.0, 400.0, 300.0];
        let figure =
            futures::executor::block_on(crate::builtins::plotting::uifigure::uifigure_builtin(
                Some(runtime.clone()),
                args(&[
                    Value::from("Name"),
                    Value::from("Controls"),
                    Value::from("Tag"),
                    Value::from("preserved"),
                    Value::from("Position"),
                    Value::Tensor(Tensor::new(position.to_vec(), vec![1, 4]).unwrap()),
                ]),
            ))
            .unwrap();
        let grid = futures::executor::block_on(create_grid_layout(
            &runtime,
            FunctionArgumentView::from_slice(std::slice::from_ref(figure.value())),
        ))
        .unwrap();
        let panel = futures::executor::block_on(create_panel(
            &runtime,
            FunctionArgumentView::from_slice(std::slice::from_ref(figure.value())),
        ))
        .unwrap();
        let label = |parent: &Value, callback: &str| {
            futures::executor::block_on(create_label(
                &runtime,
                FunctionArgumentView::from_slice(&[
                    parent.clone(),
                    Value::from("Tag"),
                    Value::from(callback),
                    Value::from("DeleteFcn"),
                    Value::from(callback),
                ]),
            ))
            .unwrap()
        };
        let kept_label = label(grid.value(), "clear_protected_label");
        let removed_label = label(panel.value(), "clear_visible_label");
        let children = |value: &Value| {
            futures::executor::block_on(crate::builtins::plotting::get::get_builtin_async(args(&[
                value.clone(),
                Value::from("Children"),
            ])))
        };
        let search = |values: &[Value]| {
            futures::executor::block_on(crate::builtins::plotting::findobj::findobj_builtin_async(
                args(values),
            ))
        };
        assert!(
            matches!(children(figure.value()).unwrap(), Value::ObjectArray(array)
            if array.data() == [panel.value().clone(), grid.value().clone()])
        );
        assert!(
            matches!(search(&[figure.value().clone(), Value::from("-depth"),
            Value::Num(1.0)]).unwrap(), Value::ObjectArray(array)
            if array.data() == [figure.value().clone(), panel.value().clone(), grid.value().clone()])
        );
        assert_eq!(
            search(&[
                figure.value().clone(),
                Value::from("Type"),
                Value::from("uigridlayout"),
            ])
            .unwrap(),
            *grid.value()
        );
        let axes = futures::executor::block_on(crate::builtins::plotting::uiaxes::uiaxes_builtin(
            Some(runtime.clone()),
            args(std::slice::from_ref(figure.value())),
        ))
        .unwrap();
        let original = selected(figure.value());
        assert!(
            matches!(children(figure.value()).unwrap(), Value::ObjectArray(array)
            if array.data() == [panel.value().clone(), grid.value().clone(), axes.value().clone()])
        );
        let surface_search = [
            figure.value().clone(),
            Value::from("Type"),
            Value::from("surface"),
        ];
        assert!(
            matches!(search(&surface_search).unwrap(), Value::ObjectArray(array)
            if array.is_empty())
        );
        assert_eq!(
            search(&[
                figure.value().clone(),
                Value::from("-depth"),
                Value::Num(1.0),
                Value::from("Type"),
                Value::from("axes"),
            ])
            .unwrap(),
            *axes.value(),
        );
        assert_eq!(
            search(&[figure.value().clone(), Value::from("flat")]).unwrap(),
            *figure.value()
        );
        let axes_selection = selected(axes.value());
        assert!(
            matches!(children(axes.value()).unwrap(), Value::ObjectArray(array)
            if array.is_empty()
                && array.class_name().is(runmat_types::standard::GRAPHICS_PLACEHOLDER))
        );
        assert_eq!(
            graphics_receiver::graphics_receiver_object(axes_selection.receiver().clone()).unwrap(),
            Some(axes.value().clone()),
        );
        {
            let other =
                RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
            let _other_scope = other.enter();
            assert!(
                graphics_receiver::graphics_receiver_object(axes_selection.receiver().clone())
                    .unwrap()
                    .is_none()
            );
            assert!(children(axes.value()).is_err());
        }
        let GraphicsReceiverKind::Axes { index, .. } = axes_selection.receiver().kind() else {
            panic!("expected exact uiaxes receiver");
        };
        let target = PreparedPlotTarget::prepare(
            resolve_axes_target(
                PropertyMutationTarget::selected(axes_selection.clone())
                    .with_runtime(Some(&runtime)),
                Some((original.figure_handle(), index)),
            )
            .unwrap(),
            false,
        )
        .unwrap();
        let surface = runmat_plot::plots::surface::SurfacePlot::from_coordinate_grids(
            vec![vec![0., 0.], vec![1., 1.]],
            vec![vec![0., 1.], vec![0., 1.]],
            vec![vec![1.; 2]; 2],
        )
        .unwrap();
        let chart = target
            .prepare_surfaces(Some(&runtime), "slice", vec![surface], vec![1, 1])
            .unwrap()
            .render_checked(
                PlotRenderOptions {
                    title: "Axes-owned title",
                    ..PlotRenderOptions::default()
                },
                || Ok(()),
            )
            .unwrap();
        assert_eq!(search(&surface_search).unwrap(), *chart.value());
        assert!(read_axes_children(Some(&runtime), &axes_selection, "get").is_err());
        assert_eq!(children(axes.value()).unwrap(), *chart.value());
        let table = futures::executor::block_on(crate::builtins::table::builtins::uitable_builtin(
            Some(runtime.clone()),
            args(&[
                figure.value().clone(),
                Value::from("Data"),
                Value::Tensor(Tensor::new(vec![7.0], vec![1, 1]).unwrap()),
            ]),
        ))
        .unwrap();
        let table_receiver = selected(table.value()).receiver().clone();
        assert!(matches!(
            children(figure.value()).unwrap(),
            Value::ObjectArray(array) if array.data()
                == [panel.value().clone(), grid.value().clone(), table.value().clone(), axes.value().clone()]
        ));
        assert_eq!(
            search(&[
                figure.value().clone(),
                Value::from("Type"),
                Value::from("uitable"),
            ])
            .unwrap(),
            *table.value(),
        );
        let original = selected(figure.value());
        let numeric_figure = Value::Num(original.figure_handle().as_u32() as f64);
        assert!(matches!(search(&[
            figure.value().clone(), Value::from("Type"), Value::from("text"),
        ]).unwrap(), Value::ObjectArray(array) if array.is_empty()));
        assert_eq!(
            search(&[
                numeric_figure.clone(),
                Value::from("Type"),
                Value::from("text")
            ])
            .unwrap(),
            Value::Tensor(
                Tensor::new(
                    vec![
                        decoration_handle(original.figure_handle(), index, PlotObjectKind::Title)
                            .unwrap()
                            .unwrap()
                    ],
                    vec![1, 1]
                )
                .unwrap()
            ),
        );
        let alias = encode_axes_handle(original.figure_handle(), index);
        // MATLAB: axes Children are the charts drawn in the axes. Title and
        // label text are axes properties whose handles stay out of Children.
        let alias_children = children(&Value::Num(alias)).unwrap();
        assert!(
            matches!(&alias_children, Value::Tensor(array) if array.len() == 1),
            "{alias_children:?}"
        );
        assert_eq!(
            alias_children,
            search(&[
                numeric_figure.clone(),
                Value::from("Type"),
                Value::from("surface")
            ])
            .unwrap()
        );
        assert_eq!(
            children(&numeric_figure).unwrap(),
            Value::Tensor(Tensor::new(vec![alias], vec![1, 1]).unwrap())
        );
        let layout = grid::layout_value(&runtime, &selected(kept_label.value()), "test").unwrap();
        let app_receivers = [
            grid.value(),
            panel.value(),
            kept_label.value(),
            removed_label.value(),
        ]
        .map(|value| selected(value).receiver().clone());
        let axes_receiver = selected(axes.value()).receiver().clone();
        let presented = host.presented.get();
        // A protected descendant still retires if its visible parent clears.
        for (control, visibility) in [(grid.value(), "off"), (removed_label.value(), "callback")] {
            let selection = selected(control);
            assert_eq!(
                read(Some(&runtime), &selection, Some("HandleVisibility"), "test").unwrap(),
                Value::string("on")
            );
            futures::executor::block_on(set(
                Some(&runtime),
                &selection,
                FunctionArgumentView::from_slice(&[
                    Value::string("HandleVisibility"),
                    Value::string(visibility),
                ]),
                "test",
            ))
            .unwrap();
            assert_eq!(
                read(Some(&runtime), &selection, Some("HandleVisibility"), "test").unwrap(),
                Value::string(visibility)
            );
            assert!(selection.ensure_current().is_ok());
        }
        assert_eq!(host.presented.get(), presented);
        assert!(
            matches!(children(panel.value()).unwrap(), Value::ObjectArray(array) if array.is_empty())
        );
        let labels = [
            figure.value().clone(),
            Value::from("Type"),
            Value::from("uilabel"),
        ];
        assert!(matches!(search(&labels).unwrap(), Value::ObjectArray(array) if array.is_empty()));
        // The handle remains valid. ShowHiddenHandles exposes the original
        // control and lets discovery reach its children.
        assert!(graphics_receiver_valid(&app_receivers[0]));
        set_root_show_hidden_handles(true);
        assert!(matches!(search(&labels).unwrap(), Value::ObjectArray(array)
            if array.data() == [removed_label.value().clone(), kept_label.value().clone()]));
        assert_eq!(children(panel.value()).unwrap(), *removed_label.value());
        set_root_show_hidden_handles(false);
        let clear = |reset| {
            let mut call = vec![figure.value().clone()];
            if reset {
                call.push(Value::from("reset"));
            }
            futures::executor::block_on(crate::builtins::plotting::clf::clf_builtin(
                Some(runtime.clone()),
                args(&call),
            ))
        };
        host.refuse.set(true);
        assert!(clear(false).is_err());
        assert!(original.ensure_current().is_ok());
        assert!(app_receivers.iter().all(graphics_receiver_valid));
        assert!(graphics_receiver_valid(&axes_receiver));
        assert!(graphics_receiver_valid(&table_receiver));
        assert_eq!(
            deletions.get(),
            0,
            "refused clear cannot run Label deletion"
        );
        host.refuse.set(false);

        assert_eq!(clear(false).unwrap(), *figure.value());
        assert_eq!(
            deletions.get(),
            1,
            "ordinary clear deletes only the visible subtree's Label"
        );
        assert!(original.ensure_current().is_err());
        assert_eq!(
            graphics_receiver::graphics_receiver_object(original.receiver().clone()).unwrap(),
            Some(figure.value().clone()),
        );
        assert!(graphics_receiver_valid(&app_receivers[0]));
        assert!(!graphics_receiver_valid(&app_receivers[1]));
        assert!(graphics_receiver_valid(&app_receivers[2]));
        assert!(!graphics_receiver_valid(&app_receivers[3]));
        assert!(!graphics_receiver_valid(&axes_receiver));
        assert!(!graphics_receiver_valid(&table_receiver));
        assert!(clone_figure(original.figure_handle())
            .unwrap()
            .ui_tables()
            .is_empty());
        assert!(children(axes.value()).is_err());
        assert!(
            graphics_receiver::graphics_receiver_object(axes_receiver.clone())
                .unwrap()
                .is_none()
        );
        assert!(
            matches!(children(figure.value()).unwrap(), Value::ObjectArray(array) if array.is_empty())
        );
        set_root_show_hidden_handles(true);
        assert_eq!(children(figure.value()).unwrap(), *grid.value());
        set_root_show_hidden_handles(false);
        assert_eq!(
            grid::layout_value(&runtime, &selected(kept_label.value()), "test").unwrap(),
            layout
        );
        {
            let current = selected(figure.value());
            let guard = registry();
            let state = current.validate(&guard).unwrap();
            assert_eq!(state.figure.name.as_deref(), Some("Controls"));
            assert_eq!(state.figure.position, position);
            assert_eq!(state.tag, "preserved");
        }

        assert_eq!(clear(true).unwrap(), *figure.value());
        assert_eq!(
            deletions.get(),
            2,
            "reset also invokes the protected Label callback"
        );
        assert_eq!(
            graphics_receiver::graphics_receiver_object(original.receiver().clone()).unwrap(),
            Some(figure.value().clone()),
        );
        assert!(app_receivers
            .iter()
            .all(|receiver| !graphics_receiver_valid(receiver)));
        assert!(
            matches!(children(figure.value()).unwrap(), Value::ObjectArray(array)
            if array.is_empty()
                && array.class_name().is(runmat_types::standard::GRAPHICS_PLACEHOLDER))
        );
        let current = selected(figure.value());
        let guard = registry();
        let state = current.validate(&guard).unwrap();
        assert!(state.app_controls.is_empty() && state.figure.app_control_frames().is_empty());
        assert!(state.figure.name.is_none());
        assert!(state.tag.is_empty());
        assert_eq!(state.figure.position, position);
        drop(guard);

        // Grid-backed and direct axes are separate selected scene paths.
        // Use the reset Figure for the Grid phase, with the losing axes
        // plotted first so protected charts have to change dense indices.
        let before_grid_callbacks = deletions.get();
        let new_grid = |callback: &str| {
            futures::executor::block_on(create_grid_layout(
                &runtime,
                FunctionArgumentView::from_slice(&[
                    figure.value().clone(),
                    Value::from("Tag"),
                    Value::from(callback),
                    Value::from("DeleteFcn"),
                    Value::from(callback),
                ]),
            ))
            .unwrap()
        };
        let visible_grid = new_grid("clear_visible_grid");
        let protected_grid = new_grid("clear_protected_grid");
        let new_axes = |parent: &Value| {
            futures::executor::block_on(crate::builtins::plotting::uiaxes::uiaxes_builtin(
                Some(runtime.clone()),
                args(std::slice::from_ref(parent)),
            ))
            .unwrap()
        };
        let visible_axes = new_axes(visible_grid.value());
        let first = new_axes(protected_grid.value());
        let second = new_axes(protected_grid.value());
        let axis = |value: &Value| {
            let selected = selected(value);
            let GraphicsReceiverKind::Axes { index, .. } = selected.receiver().kind() else {
                panic!("expected exact grid axes");
            };
            (index, selected.receiver().clone())
        };
        let (visible_index, visible_receiver) = axis(visible_axes.value());
        let (first_index, first_receiver) = axis(first.value());
        let (second_index, second_receiver) = axis(second.value());
        let line = |axes: &Value, sample: f64| {
            let values =
                Value::Tensor(Tensor::new(vec![sample, sample + 1.0], vec![1, 2]).unwrap());
            futures::executor::block_on(crate::builtins::plotting::plot::plot_builtin_registered(
                Some(runtime.clone()),
                args(&[axes.clone(), values]),
            ))
            .map(|handles| crate::builtins::plotting::plot::first_line_handle(&handles))
            .unwrap() as u64
        };
        let ids = [
            line(visible_axes.value(), 10.0),
            line(first.value(), 30.0),
            line(second.value(), 50.0),
        ];
        let charts = ids.map(|id| plot_child_graphics_receiver(id).unwrap().unwrap());
        let title = crate::builtins::plotting::title::title_builtin(args(&[
            first.value().clone(),
            Value::from("Retained grid chart"),
        ]))
        .unwrap();
        let title_receiver = plot_child_graphics_receiver(title as u64).unwrap().unwrap();
        let handle = current.figure_handle();
        link_axes(
            vec![
                (handle, visible_index),
                (handle, first_index),
                (handle, second_index),
            ],
            Some(LinkAxesMode::X),
        )
        .unwrap();
        select_axes_for_figure(handle, second_index).unwrap();
        let first_layout = super::super::app_axes::read_grid_property(
            Some(&runtime),
            &selected(first.value()),
            "layout",
            "get",
        )
        .unwrap();
        let first_layout_receiver = selected(&first_layout).receiver().clone();
        let first_alias = encode_axes_handle(handle, first_index);
        let visible_alias = encode_axes_handle(handle, visible_index);
        futures::executor::block_on(set(
            Some(&runtime),
            &selected(protected_grid.value()),
            FunctionArgumentView::from_slice(&[
                Value::from("HandleVisibility"),
                Value::from("off"),
            ]),
            "test",
        ))
        .unwrap();
        let before = selected(figure.value());
        let data_indices = |expected: [Option<usize>; 3], active: usize, linked: &[usize]| {
            let guard = registry();
            assert_eq!(
                ids.map(|id| guard
                    .plot_children
                    .get(&id)
                    .and_then(PlotChildHandleState::plot_index)),
                expected
            );
            let state = &guard.figures[&handle];
            assert_eq!(state.active_axes, active);
            assert_eq!(state.figure.active_axes_index, active);
            assert_eq!(guard.link_axes_groups.len(), 1);
            assert_eq!(
                guard.link_axes_groups[0].targets,
                linked
                    .iter()
                    .map(|&index| (handle, index))
                    .collect::<Vec<_>>(),
            );
        };
        data_indices(
            [Some(0), Some(1), Some(2)],
            second_index,
            &[visible_index, first_index, second_index],
        );
        host.refuse.set(true);
        assert!(clear(false).is_err());
        host.refuse.set(false);
        let cancellation = runmat_execution::CancellationSource::new();
        let cancellable = runtime
            .clone()
            .with_cancellation_token(cancellation.token());
        host.cancel_on_stage.replace(Some(cancellation));
        assert!(
            futures::executor::block_on(crate::builtins::plotting::clf::clf_builtin(
                Some(cancellable.clone()),
                crate::call::BuiltinArguments::from_borrowed(
                    std::slice::from_ref(figure.value()),
                    Some(&cancellable)
                )
                .unwrap(),
            ))
            .is_err()
        );
        assert!(before.ensure_current().is_ok());
        assert_eq!(deletions.get(), before_grid_callbacks);
        assert!(charts.iter().all(graphics_receiver_valid));
        assert!(graphics_receiver_valid(&title_receiver));
        data_indices(
            [Some(0), Some(1), Some(2)],
            second_index,
            &[visible_index, first_index, second_index],
        );

        assert_eq!(clear(false).unwrap(), *figure.value());
        assert_eq!(
            deletions.get(),
            before_grid_callbacks + 1,
            "ordinary clear invokes only the visible Grid callback"
        );
        assert_eq!(
            read(
                Some(&runtime),
                &selected(protected_grid.value()),
                Some("BeingDeleted"),
                "get"
            )
            .unwrap(),
            Value::Bool(false),
        );
        assert!(!graphics_receiver_valid(&visible_receiver));
        assert!(!graphics_receiver_valid(&charts[0]));
        assert!(decode_axes_handle(visible_alias).is_err());
        assert_eq!(
            decode_axes_handle(first_alias).unwrap(),
            (handle, first_index)
        );
        for retained in [
            &first_receiver,
            &second_receiver,
            &charts[1],
            &charts[2],
            &title_receiver,
            &first_layout_receiver,
        ] {
            assert!(graphics_receiver_valid(retained));
        }
        data_indices(
            [None, Some(0), Some(1)],
            second_index,
            &[first_index, second_index],
        );
        let snapshot = clone_figure(handle).unwrap();
        assert_eq!(snapshot.plot_axes_indices(), &[first_index, second_index]);
        assert_eq!(
            snapshot
                .axes_metadata(first_index)
                .unwrap()
                .title
                .as_deref(),
            Some("Retained grid chart")
        );

        assert_eq!(clear(true).unwrap(), *figure.value());
        assert_eq!(
            deletions.get(),
            before_grid_callbacks + 2,
            "reset invokes the retained Grid callback exactly once"
        );
        assert!(charts
            .iter()
            .all(|receiver| !graphics_receiver_valid(receiver)));
        for retired in [
            &first_receiver,
            &second_receiver,
            &title_receiver,
            &first_layout_receiver,
        ] {
            assert!(!graphics_receiver_valid(retired));
        }
        let retired = crate::builtins::plotting::title::title_builtin(args(&[
            first.value().clone(),
            Value::from("Must not retarget"),
        ]))
        .unwrap_err();
        assert_eq!(
            retired.identifier(),
            Some("RunMat:graphics:ReceiverRetired")
        );
        assert!(registry().link_axes_groups.is_empty());
    });
}

#[test]
fn ordinary_figure_with_classic_controls_has_no_axes_until_plotted() {
    let _registry = lock_plot_test_registry();
    runmat_gc::gc_test_context(|| {
        reset_plot_state();
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let host = Rc::new(Host::default());
        let runtime = runtime.with_service_ports(
            RuntimeServicePorts::default().with_graphics_presentation(host.clone()),
        );
        let _scope = runtime.enter();
        let figure_args = [
            Value::string("Name"),
            Value::string("Classic controls"),
            Value::string("Position"),
            Value::Tensor(
                runmat_value::Tensor::new(vec![700.0, 30.0, 360.0, 240.0], vec![1, 4]).unwrap(),
            ),
        ];
        let ordinary = Value::Num(
            crate::builtins::plotting::figure::figure_builtin(
                Some(runtime.clone()),
                crate::call::BuiltinArguments::from_borrowed(&figure_args, Some(&runtime)).unwrap(),
            )
            .unwrap(),
        );
        let handle = current_figure_handle();
        let describe = |figure: &runmat_plot::plots::Figure| {
            format!(
                "plots={} axes_count={} axes0={:?}",
                figure.len(),
                figure.axes_count(),
                figure.axes_metadata(0)
            )
        };
        let args = [
            ordinary,
            Value::string("Style"),
            Value::string("pushbutton"),
            Value::string("String"),
            Value::string("Plot"),
            Value::string("Position"),
            Value::Tensor(
                runmat_value::Tensor::new(vec![20.0, 180.0, 100.0, 26.0], vec![1, 4]).unwrap(),
            ),
        ];
        futures::executor::block_on(create_classic_control(
            &runtime,
            FunctionArgumentView::from_slice(&args),
        ))
        .unwrap();
        let figure = clone_figure(handle).unwrap();
        assert_eq!(figure.kind(), FigureKind::Plot);
        assert!(!figure.app_control_frames().is_empty());
        assert!(!figure.draws_default_plot_area(), "{}", describe(&figure));
        close_figure(Some(handle)).unwrap();
    });
}

#[test]
fn classic_control_frames_mark_only_an_authored_font_size() {
    let _registry = lock_plot_test_registry();
    runmat_gc::gc_test_context(|| {
        reset_plot_state();
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let host = Rc::new(Host::default());
        let runtime = runtime.with_service_ports(
            RuntimeServicePorts::default().with_graphics_presentation(host.clone()),
        );
        let _scope = runtime.enter();
        let ordinary = Value::Num(
            crate::builtins::plotting::figure::figure_builtin(
                Some(runtime.clone()),
                crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
            )
            .unwrap(),
        );
        let handle = current_figure_handle();
        for args in [
            vec![
                ordinary.clone(),
                Value::string("Style"),
                Value::string("pushbutton"),
            ],
            vec![
                ordinary.clone(),
                Value::string("Style"),
                Value::string("text"),
                Value::string("FontSize"),
                Value::Num(9.0),
            ],
        ] {
            futures::executor::block_on(create_classic_control(
                &runtime,
                FunctionArgumentView::from_slice(&args),
            ))
            .unwrap();
        }
        let figure = clone_figure(handle).unwrap();
        let frames = figure.app_control_frames();
        assert_eq!(frames.len(), 2);
        // The default FontSize still reads back, but hosts paint their own
        // default control text size until the user sets FontSize.
        assert!(!frames[0].font_size_set);
        assert!(frames[1].font_size_set);
        assert_eq!(frames[1].points, 9.0);
        assert!(frames.iter().all(|frame| frame.placeholder.is_empty()));
        close_figure(Some(handle)).unwrap();
    });
}

#[cfg(all(feature = "app-ui", feature = "gui", not(target_arch = "wasm32")))]
#[test]
fn grid_uicontrol_and_component_callback_policy() {
    let _registry = lock_plot_test_registry();
    runmat_gc::gc_test_context(|| {
        reset_plot_state();
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let limit = std::num::NonZeroUsize::new(8).unwrap();
        let queue = RuntimeGraphicsCallbackQueue::new_for_selected(&runtime, limit, limit);
        let executions = Rc::new(std::cell::Cell::new(0));
        let close_on_callback = Rc::new(RefCell::new(None));
        let lazy_surface = Rc::new(LazySurface::default());
        let host = Rc::new(Host {
            lazy_surface: Some(lazy_surface.clone()),
            ..Host::default()
        });
        let runtime = runtime.with_service_ports(
            RuntimeServicePorts::default()
                .with_graphics_presentation(host.clone())
                .with_graphics_callback_queue(queue.downgrade())
                .with_source_evaluation(Rc::new(EvaluateCallback {
                    calls: executions.clone(),
                    close: close_on_callback.clone(),
                })),
        );
        let _scope = runtime.enter();
        let figure =
            futures::executor::block_on(crate::builtins::plotting::uifigure::uifigure_builtin(
                Some(runtime.clone()),
                crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
            ))
            .unwrap();
        let call = |name: &str, args: &[Value]| {
            futures::executor::block_on(crate::call_builtin_async_with_outputs_in_context(
                &runtime, name, args, 1,
            ))
        };
        host.menu_owner.set(Some(runtime.local_identity()));
        let outer = call("uigridlayout", std::slice::from_ref(figure.value())).unwrap();
        // A uicontrol takes a grid cell like any other grid child.
        let control = call(
            "uicontrol",
            &[
                Value::from("Parent"),
                outer.value().clone(),
                Value::from("Style"),
                Value::from("pushbutton"),
                Value::from("String"),
                Value::from("Run"),
            ],
        )
        .unwrap();
        let control_parent = read(
            Some(&runtime),
            &selected(control.value()),
            Some("Parent"),
            "test",
        )
        .unwrap();
        assert!(selected(&control_parent)
            .receiver()
            .shares_lease(selected(outer.value()).receiver()));
        // A UI component keeps its own Interruptible and BusyAction, and
        // the callback policy reads them.
        let field = call(
            "uieditfield",
            &[
                figure.value().clone(),
                Value::from("numeric"),
                Value::from("Interruptible"),
                Value::from("off"),
                Value::from("BusyAction"),
                Value::from("cancel"),
            ],
        )
        .unwrap();
        let field_selection = selected(field.value());
        assert_eq!(
            read(
                Some(&runtime),
                &field_selection,
                Some("Interruptible"),
                "test"
            )
            .unwrap(),
            Value::Bool(false)
        );
        assert_eq!(
            read(Some(&runtime), &field_selection, Some("BusyAction"), "test").unwrap(),
            Value::CharArray(runmat_value::CharArray::new_row("cancel"))
        );
        let policy =
            super::callback_execution_policy(&runtime, field_selection.receiver()).unwrap();
        assert!(!policy.interruptible && policy.cancel_when_busy);
        let button = call("uibutton", std::slice::from_ref(figure.value())).unwrap();
        let policy =
            super::callback_execution_policy(&runtime, selected(button.value()).receiver())
                .unwrap();
        assert!(policy.interruptible && !policy.cancel_when_busy);
        // R2026a GridLayout BusyAction reads 'queue' and takes 'cancel'.
        let char = |text: &str| Value::CharArray(runmat_value::CharArray::new_row(text));
        let grid = selected(outer.value());
        assert_eq!(
            read(Some(&runtime), &grid, Some("BusyAction"), "test").unwrap(),
            char("queue")
        );
        call(
            "set",
            &[
                outer.value().clone(),
                Value::from("BusyAction"),
                Value::from("cancel"),
            ],
        )
        .unwrap();
        assert_eq!(
            read(
                Some(&runtime),
                &selected(outer.value()),
                Some("BusyAction"),
                "test"
            )
            .unwrap(),
            char("cancel")
        );
        assert!(call(
            "set",
            &[
                outer.value().clone(),
                Value::from("BusyAction"),
                Value::from("later")
            ],
        )
        .is_err());
        // R2026a CheckBox and Button Interpreter: 'none' by default, then 'tex'.
        for constructor in ["uicheckbox", "uibutton"] {
            let control = call(
                constructor,
                &[
                    figure.value().clone(),
                    Value::from("Text"),
                    Value::from("\\alpha"),
                ],
            )
            .unwrap();
            let selection = selected(control.value());
            assert_eq!(
                read(Some(&runtime), &selection, Some("Interpreter"), "test").unwrap(),
                char("none")
            );
            // A check box's FontColor reads the theme text color; a button's
            // reads `[]` (theme text on the theme face). Both set back unchanged.
            let font_color = read(Some(&runtime), &selection, Some("FontColor"), "test").unwrap();
            if constructor == "uibutton" {
                assert!(matches!(&font_color, Value::Tensor(rgb) if rgb.is_empty()));
            } else {
                assert!(matches!(&font_color, Value::Tensor(rgb) if rgb.shape() == [1, 3]));
            }
            call(
                "set",
                &[
                    control.value().clone(),
                    Value::from("FontColor"),
                    font_color,
                ],
            )
            .unwrap();
            assert_eq!(
                read(
                    Some(&runtime),
                    &selected(control.value()),
                    Some("InnerPosition"),
                    "test"
                )
                .unwrap(),
                read(
                    Some(&runtime),
                    &selected(control.value()),
                    Some("Position"),
                    "test"
                )
                .unwrap()
            );
            call(
                "set",
                &[
                    control.value().clone(),
                    Value::from("Interpreter"),
                    Value::from("tex"),
                ],
            )
            .unwrap();
            assert_eq!(
                read(
                    Some(&runtime),
                    &selected(control.value()),
                    Some("Interpreter"),
                    "test"
                )
                .unwrap(),
                char("tex")
            );
            assert!(call(
                "set",
                &[
                    control.value().clone(),
                    Value::from("Interpreter"),
                    Value::from("bold")
                ],
            )
            .is_err());
        }
    });
}

/// getappdata.html and setappdata.html: application data on an app control
/// and on a menu item, through the same receiver owner as figures and axes.
#[test]
fn application_data_round_trips_on_app_controls_and_menus() {
    let _registry = lock_plot_test_registry();
    runmat_gc::gc_test_context(|| {
        reset_plot_state();
        let _clean_exit = crate::builtins::plotting::state::ResetPlotStateOnDrop;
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
        let call = |name: &str, args: &[Value], outputs: usize| {
            futures::executor::block_on(crate::call_builtin_async_with_outputs_in_context(
                &runtime, name, args, outputs,
            ))
        };
        let parent =
            futures::executor::block_on(crate::builtins::plotting::uifigure::uifigure_builtin(
                Some(runtime.clone()),
                crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
            ))
            .unwrap();
        let button = futures::executor::block_on(create(
            &runtime,
            parent.value(),
            AppControlFrame::defaults(0, AppControlKind::StateButton { value: false }),
        ))
        .unwrap();
        use super::super::app_menu::{self, Role};
        let menu = futures::executor::block_on(app_menu::construct(
            &runtime,
            Role::Item,
            FunctionArgumentView::from_slice(&[
                parent.value().clone(),
                Value::from("Text"),
                Value::from("File"),
            ]),
        ))
        .unwrap();
        let clicks =
            Value::Tensor(runmat_value::Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap());
        for (receiver, name, value) in [
            (button.value(), "Clicks", clicks.clone()),
            (menu.value(), "Count", Value::Num(3.0)),
        ] {
            call(
                "setappdata",
                &[receiver.clone(), Value::from(name), value.clone()],
                0,
            )
            .unwrap();
            let read = call("getappdata", &[receiver.clone(), Value::from(name)], 1).unwrap();
            assert_eq!(read.value(), &value);
            let missing =
                call("getappdata", &[receiver.clone(), Value::from("Missing")], 1).unwrap();
            assert!(matches!(missing.value(), Value::Tensor(t) if t.is_empty()));
            let all = call("getappdata", std::slice::from_ref(receiver), 1).unwrap();
            let Value::Struct(fields) = all.value() else {
                panic!("getappdata(h) returns a structure");
            };
            assert!(fields.field_names().any(|field| field == name));
        }
    });
}

/// waitfor.html: `waitfor(obj,propname)` and `waitfor(obj,propname,propvalue)`
/// for app-control Text, edit-field Value and numeric Limits, plus the
/// three-argument form returning when the control is deleted.
#[cfg(feature = "app-ui")]
#[test]
fn app_control_text_value_and_limits_waits_latch_matching_commits() {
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
        // The test host admits public app constructors only for the runtime
        // that owns its selected surface.
        host.menu_owner.set(Some(runtime.local_identity()));
        let parent =
            futures::executor::block_on(crate::builtins::plotting::uifigure::uifigure_builtin(
                Some(runtime.clone()),
                crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
            ))
            .unwrap();
        let make = |name: &'static str, args: &[Value]| {
            let mut all = vec![parent.value().clone()];
            all.extend_from_slice(args);
            futures::executor::block_on(create_public_control(
                &runtime,
                FunctionArgumentView::from_slice(&all),
                name,
            ))
            .unwrap()
        };
        let label = make("uilabel", &[Value::from("Text"), Value::from("Ready")]);
        let text_field = make(
            "uieditfield",
            &[Value::from("text"), Value::from("Value"), Value::from("a")],
        );
        let numeric = make(
            "uieditfield",
            &[
                Value::from("numeric"),
                Value::from("Value"),
                Value::Num(1.0),
            ],
        );
        let wait = |args: &[Value]| {
            let runtime = &runtime;
            let args = crate::call::BuiltinArguments::from_borrowed(args, Some(runtime)).unwrap();
            Box::pin(async move {
                #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
                {
                    runtime.wait_for_selected_app_control_arguments(args).await
                }
                #[cfg(not(all(feature = "gui", not(target_arch = "wasm32"))))]
                {
                    match wait::AppControlWaitRequest::prepare(runtime, args)? {
                        Some(request) => request.observe(runtime).await,
                        None => Ok(FigureWaitOutcome::Retired),
                    }
                }
            })
        };
        let waker = futures::task::noop_waker();
        let poll_wait = |wait: Pin<&mut dyn Future<Output = BuiltinResult<FigureWaitOutcome>>>| {
            wait.poll(&mut Context::from_waker(&waker))
        };
        let satisfied = |poll: Poll<BuiltinResult<FigureWaitOutcome>>| {
            matches!(poll, Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied)))
        };
        let set_property = |control: &Value, name: &str, value: Value| {
            futures::executor::block_on(
                crate::builtins::plotting::properties::set_receiver_properties_with_runtime(
                    Some(&runtime),
                    control,
                    FunctionArgumentView::from_slice(&[Value::from(name), value]),
                    "set",
                ),
            )
            .unwrap()
            .unwrap();
        };

        // Label Text: change, then a named value.
        let mut text_changes = wait(&[label.value().clone(), Value::from("Text")]);
        let mut text_equals = wait(&[
            label.value().clone(),
            Value::from(" text "),
            Value::from("Done"),
        ]);
        assert!(poll_wait(text_changes.as_mut()).is_pending());
        assert!(poll_wait(text_equals.as_mut()).is_pending());
        set_property(label.value(), "Text", Value::from("Working"));
        assert!(satisfied(poll_wait(text_changes.as_mut())));
        assert!(poll_wait(text_equals.as_mut()).is_pending());
        set_property(label.value(), "Text", Value::from("Done"));
        assert!(satisfied(poll_wait(text_equals.as_mut())));
        let mut text_current = wait(&[
            label.value().clone(),
            Value::from("Text"),
            Value::string("Done"),
        ]);
        assert!(satisfied(poll_wait(text_current.as_mut())));

        // Text edit field Value.
        let mut text_value = wait(&[
            text_field.value().clone(),
            Value::from("Value"),
            Value::from("b"),
        ]);
        assert!(poll_wait(text_value.as_mut()).is_pending());
        set_property(text_field.value(), "Value", Value::from("c"));
        assert!(poll_wait(text_value.as_mut()).is_pending());
        set_property(text_field.value(), "Value", Value::from("b"));
        assert!(satisfied(poll_wait(text_value.as_mut())));

        // Numeric edit field Value and Limits.
        let mut numeric_equals = wait(&[
            numeric.value().clone(),
            Value::from("Value"),
            Value::Num(5.0),
        ]);
        let mut numeric_changes = wait(&[numeric.value().clone(), Value::from("Value")]);
        assert!(poll_wait(numeric_equals.as_mut()).is_pending());
        assert!(poll_wait(numeric_changes.as_mut()).is_pending());
        set_property(numeric.value(), "Value", Value::Num(3.0));
        assert!(satisfied(poll_wait(numeric_changes.as_mut())));
        assert!(poll_wait(numeric_equals.as_mut()).is_pending());
        set_property(numeric.value(), "Value", Value::Num(5.0));
        assert!(satisfied(poll_wait(numeric_equals.as_mut())));
        let limits =
            || Value::Tensor(runmat_value::Tensor::new(vec![0.0, 10.0], vec![1, 2]).unwrap());
        let mut limits_equal = wait(&[numeric.value().clone(), Value::from("Limits"), limits()]);
        assert!(poll_wait(limits_equal.as_mut()).is_pending());
        set_property(numeric.value(), "Limits", limits());
        assert!(satisfied(poll_wait(limits_equal.as_mut())));
        // A label has no Limits. waitfor.html: an invalid property name
        // keeps execution blocked; deleting the control ends the wait below.
        let mut no_limits = wait(&[label.value().clone(), Value::from("Limits")]);
        assert!(poll_wait(no_limits.as_mut()).is_pending());
        set_property(label.value(), "Text", Value::from("still no Limits"));
        assert!(poll_wait(no_limits.as_mut()).is_pending());

        // The three-argument form returns when the control is deleted.
        let mut never = wait(&[
            label.value().clone(),
            Value::from("Text"),
            Value::from("never"),
        ]);
        assert!(poll_wait(never.as_mut()).is_pending());
        assert!(futures::executor::block_on(try_delete(Some(&runtime), label.value())).unwrap());
        assert!(matches!(
            poll_wait(never.as_mut()),
            Poll::Ready(Ok(FigureWaitOutcome::Retired))
        ));
        assert!(matches!(
            poll_wait(no_limits.as_mut()),
            Poll::Ready(Ok(FigureWaitOutcome::Retired))
        ));
    })
}

type PendingControlWait<'a> =
    std::pin::Pin<Box<dyn std::future::Future<Output = BuiltinResult<FigureWaitOutcome>> + 'a>>;

/// Enter `waitfor(control, ...)` through the selected host the way the
/// builtin does, without driving it: the caller polls it like a suspended
/// program between host events.
fn pending_control_wait<'a>(runtime: &'a RuntimeContext, args: &[Value]) -> PendingControlWait<'a> {
    let args = crate::call::BuiltinArguments::from_borrowed(args, Some(runtime)).unwrap();
    Box::pin(async move {
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        {
            runtime.wait_for_selected_app_control_arguments(args).await
        }
        #[cfg(not(all(feature = "gui", not(target_arch = "wasm32"))))]
        {
            match wait::AppControlWaitRequest::prepare(runtime, args)? {
                Some(request) => request.observe(runtime).await,
                None => Ok(FigureWaitOutcome::Retired),
            }
        }
    })
}

fn poll_control_wait(
    wait: &mut PendingControlWait<'_>,
) -> std::task::Poll<BuiltinResult<FigureWaitOutcome>> {
    let waker = futures::task::noop_waker();
    wait.as_mut()
        .poll(&mut std::task::Context::from_waker(&waker))
}

fn control_wait_satisfied(wait: &mut PendingControlWait<'_>) -> bool {
    matches!(
        poll_control_wait(wait),
        std::task::Poll::Ready(Ok(FigureWaitOutcome::PropertySatisfied))
    )
}

#[path = "tests/grid_axes_replot.rs"]
mod grid_axes_replot;
