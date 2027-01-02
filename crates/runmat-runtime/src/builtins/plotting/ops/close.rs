//! MATLAB-compatible `close` builtin.

#[cfg(test)]
use runmat_value::Value;

#[cfg(test)]
use super::op_common::figure_actions::{parse_close_action, CloseTarget};
use super::op_common::figure_actions::{parse_close_action_view, CloseAction};
#[cfg(test)]
use super::state::{figure_handles, FigureHandle};

pub(crate) async fn close_plot_targets(
    runtime: Option<&crate::context::RuntimeContext>,
    rest: crate::call::FunctionArgumentView<'_>,
) -> crate::BuiltinResult<f64> {
    let mut retirement = super::state::callbacks::retire_revoked_values_on_exit(runtime);
    let action = parse_close_action_view(rest)?;
    let all = matches!(action, CloseAction::All);
    for receiver in super::state::session_close_targets(runtime, action)? {
        if all && !super::state::graphics_receiver_valid(&receiver) {
            continue;
        }
        #[cfg(any(test, feature = "app-ui"))]
        if let Some(runtime) = runtime {
            if super::state::app_menu::close_owned_figure_menus(runtime, &receiver).await? {
                continue;
            }
        }
        if let Err(error) = super::state::close_figure_receiver("close", &receiver) {
            if all && !super::state::graphics_receiver_valid(&receiver) {
                continue;
            }
            return Err(error);
        }
        retirement.arm();
    }
    Ok(1.0)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::builtins::plotting::{
        figure::figure_builtin, lock_plot_test_context, reset_hold_state_for_run, reset_plot_state,
        tests::ensure_plot_test_env, PlotTestLockGuard,
    };
    use runmat_value::{IntegerStorage, Tensor};

    fn close_plot_targets(values: &[Value]) -> crate::BuiltinResult<f64> {
        futures::executor::block_on(super::close_plot_targets(
            None,
            crate::call::FunctionArgumentView::from_slice(values),
        ))
    }

    fn setup_plot_tests() -> PlotTestLockGuard {
        let guard = lock_plot_test_context();
        ensure_plot_test_env();
        reset_plot_state();
        reset_hold_state_for_run();
        guard
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn parse_defaults_to_current() {
        let _guard = setup_plot_tests();
        assert!(matches!(
            parse_close_action(&[]).unwrap(),
            CloseAction::Current
        ));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn parse_numeric_handles() {
        let _guard = setup_plot_tests();
        let values = vec![Value::Num(3.0), Value::Num(1.0)];
        match parse_close_action(&values).unwrap() {
            CloseAction::Handles(handles) => {
                assert_eq!(handles.len(), 2);
                assert_eq!(handles[0].handle().as_u32(), 3);
                assert_eq!(handles[1].handle().as_u32(), 1);
            }
            other => panic!("unexpected variant: {other:?}"),
        }
    }

    #[test]
    fn parse_all_integer_figure_number_classes_exactly() {
        let storages = [
            IntegerStorage::I8(vec![3]),
            IntegerStorage::I16(vec![3]),
            IntegerStorage::I32(vec![3]),
            IntegerStorage::I64(vec![3]),
            IntegerStorage::U8(vec![3]),
            IntegerStorage::U16(vec![3]),
            IntegerStorage::U32(vec![3]),
            IntegerStorage::U64(vec![3]),
        ];

        for storage in storages {
            let value = Value::Tensor(Tensor::new_integer(storage, vec![1, 1]).expect("figure"));
            let CloseAction::Handles(handles) = parse_close_action(&[value]).unwrap() else {
                panic!("expected integer figure target");
            };
            assert_eq!(handles.len(), 1);
            assert_eq!(handles[0].handle(), FigureHandle::from(3));
        }
    }

    #[test]
    fn integer_figure_numbers_enforce_positive_u32_bounds() {
        for storage in [
            IntegerStorage::I64(vec![-1]),
            IntegerStorage::U64(vec![u32::MAX as u64 + 1]),
        ] {
            let value = Value::Tensor(Tensor::new_integer(storage, vec![1, 1]).expect("figure"));
            assert!(parse_close_action(&[value]).is_err());
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn parse_all_flag() {
        let _guard = setup_plot_tests();
        let values = vec![Value::String("all".to_string().into())];
        assert!(matches!(
            parse_close_action(&values).unwrap(),
            CloseAction::All
        ));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn close_current_is_noop_when_no_figures_exist() {
        let _guard = setup_plot_tests();
        assert!(figure_handles().is_empty());

        let result = close_plot_targets(&[]).expect("bare close should be safe with no figures");
        assert_eq!(result, 1.0);
        assert!(figure_handles().is_empty());
    }

    #[test]
    fn close_respects_session_selection_reuse_and_foreign_targets() {
        use super::super::state::{
            current_figure_handle, figure_graphics_receiver, graphics_receiver_valid,
            new_figure_handle, select_figure, select_figure_identity,
        };
        let _guard = setup_plot_tests();
        let make = || {
            crate::context::RuntimeContext::new(std::rc::Rc::new(
                crate::execution::RuntimeExecutionService::new(),
            ))
        };
        let a = make();
        let b = make();
        let close = |session: &crate::context::RuntimeContext, values: &[Value]| {
            futures::executor::block_on(super::close_plot_targets(
                Some(session),
                crate::call::FunctionArgumentView::from_slice(values),
            ))
        };
        {
            let _active = a.enter();
            select_figure(40.into());
            select_figure(41.into());
        }
        let foreign = {
            let _active = b.enter();
            select_figure(2.into());
            figure_graphics_receiver(2.into()).unwrap().unwrap()
        };
        {
            let _active = a.enter();
            assert_eq!(current_figure_handle(), FigureHandle::from(41));
            assert!(select_figure_identity(2.into()).is_none());
            assert!(close(&a, &[Value::Num(2.)]).is_err());
            close(&a, &[]).unwrap();
            assert_eq!(figure_handles(), vec![FigureHandle::from(40)]);
            assert_ne!(new_figure_handle(), FigureHandle::from(2));
            close(&a, &[Value::from("all")]).unwrap();
            assert!(figure_handles().is_empty());
            close(&a, &[]).unwrap();
        }
        {
            let _active = b.enter();
            assert!(graphics_receiver_valid(&foreign));
            assert_eq!(current_figure_handle(), FigureHandle::from(2));
            close(&b, &[]).unwrap();
            assert!(!graphics_receiver_valid(&foreign));
            select_figure(40.into());
        }
        {
            let _active = a.enter();
            close(&a, &[Value::from("all")]).unwrap();
        }
        assert_eq!(figure_handles(), vec![FigureHandle::from(40)]);
    }

    #[test]
    fn close_explicit_and_all_forms_return_scalar_one_on_success() {
        let _guard = setup_plot_tests();
        figure_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(7.0)]),
        )
        .expect("figure 7");
        assert_eq!(close_plot_targets(&[Value::Num(7.0)]).unwrap(), 1.0);

        figure_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(8.0)]),
        )
        .expect("figure 8");
        figure_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(9.0)]),
        )
        .expect("figure 9");
        assert_eq!(
            close_plot_targets(&[Value::String("all".to_string().into())]).unwrap(),
            1.0
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn close_explicit_missing_handle_still_errors() {
        let _guard = setup_plot_tests();
        assert!(figure_handles().is_empty());

        let err = close_plot_targets(&[Value::Num(99.0)]).expect_err("explicit missing handle");
        assert!(
            err.message().contains("figure handle 99 does not exist"),
            "unexpected error: {}",
            err.message()
        );
    }

    #[test]
    fn close_typed_figure_preserves_exact_receiver_and_rejects_other_objects() {
        let _guard = setup_plot_tests();
        runmat_gc::gc_test_context(|| {
            use super::super::state::{
                axes_graphics_receiver, clone_figure, figure_graphics_receiver,
                graphics_receiver_object, graphics_receiver_valid, select_figure,
            };

            let handle = FigureHandle::from(7);
            select_figure(handle);
            let receiver = figure_graphics_receiver(handle).unwrap().unwrap();
            let figure = graphics_receiver_object(receiver.clone()).unwrap().unwrap();
            let axes_receiver = axes_graphics_receiver(handle, 0).unwrap().unwrap();
            let axes = graphics_receiver_object(axes_receiver.clone())
                .unwrap()
                .unwrap();
            assert!(close_plot_targets(&[axes]).is_err());
            let unrelated = Value::HandleObject(runmat_value::HandleRef {
                class_name: "Unrelated".into(),
                target: runmat_gc::gc_allocate(Value::Object(runmat_value::ObjectInstance::new(
                    "Unrelated",
                )))
                .unwrap(),
                valid: true,
            });
            assert!(close_plot_targets(&[unrelated]).is_err());
            let mut wrong_class = figure.clone();
            let Value::HandleObject(wrong_handle) = &mut wrong_class else {
                panic!("expected graphics handle object");
            };
            wrong_handle.class_name = runmat_types::standard::AXES.into();
            assert!(close_plot_targets(&[wrong_class]).is_err());
            assert!(graphics_receiver_valid(&receiver));

            // Retain admission across replacement to test the mutation fence,
            // independently of the parser's retired-object check.
            let CloseAction::Handles(targets) =
                parse_close_action(std::slice::from_ref(&figure)).unwrap()
            else {
                panic!("expected exact Figure target");
            };
            let CloseTarget::Receiver(selected) = &targets[0] else {
                panic!("typed Figure must retain its receiver");
            };
            assert_eq!(
                close_plot_targets(std::slice::from_ref(&figure)).unwrap(),
                1.0
            );
            assert!(!graphics_receiver_valid(&receiver));
            assert!(!graphics_receiver_valid(&axes_receiver));
            select_figure(handle);
            let replacement = figure_graphics_receiver(handle).unwrap().unwrap();
            assert!(
                super::super::state::close_figure_receiver("close", selected.receiver()).is_err()
            );
            assert!(close_plot_targets(&[figure]).is_err());
            assert!(graphics_receiver_valid(&replacement));
            assert!(clone_figure(handle).is_some());
            let replacement = graphics_receiver_object(replacement).unwrap().unwrap();
            assert_eq!(
                close_plot_targets(&[Value::Num(7.0), replacement]).unwrap(),
                1.0
            );
            assert!(clone_figure(handle).is_none());
        });
    }

    #[test]
    fn close_catalog_infers_host_double_status() {
        use runmat_types::*;
        let numeric = ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        });
        let input = ValueFact::proven(
            numeric.clone(),
            ShapeFact::from(vec![Some(3), Some(1)]),
            StorageFact::Dense,
        );
        let request = CallRequest {
            arguments: vec![input; 1],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        };
        let result =
            runmat_builtins::infer_catalog_call(&runmat_builtins::CLOSE_CATALOG_ENTRY, &request);
        assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
        assert_eq!(result.outputs.len(), 1);
        let output = &result.outputs[0];
        assert_eq!(output.kind, numeric);
        assert_eq!(output.shape, ShapeFact::Scalar);
        assert_eq!(output.storage, StorageFact::Scalar);
        assert_eq!(output.residency, ResidencyFact::Host);
    }
}
