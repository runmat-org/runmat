//! MATLAB-compatible `close` builtin.

use std::collections::BTreeMap;

#[cfg(test)]
use runmat_value::Value;

#[cfg(test)]
use super::op_common::figure_actions::parse_close_action;
use super::op_common::figure_actions::{parse_close_action_view, CloseAction, CloseTarget};
#[cfg(any(test, feature = "menu-qualification"))]
use super::state::FigureHandle;
use super::state::{close_figure, close_figure_with_builtin, figure_handles};

pub(crate) async fn close_plot_targets(
    runtime: Option<&crate::context::RuntimeContext>,
    rest: crate::call::FunctionArgumentView<'_>,
) -> crate::BuiltinResult<f64> {
    let mut retirement = super::state::callbacks::retire_revoked_values_on_exit(runtime);
    match parse_close_action_view(rest)? {
        CloseAction::Current => {
            if figure_handles().is_empty() {
                return Ok(1.0);
            }
            #[cfg(any(test, feature = "menu-qualification"))]
            if close_selected_menus(runtime, None, None).await? {
                return Ok(1.0);
            }
            close_figure_with_builtin("close", None)?;
            retirement.arm();
            Ok(1.0)
        }
        CloseAction::Handles(handles) => {
            let mut unique = BTreeMap::new();
            for target in handles {
                let id = target.handle().as_u32();
                // A numeric alias must never discard an exact receiver lease.
                if matches!(&target, CloseTarget::Receiver(_)) || !unique.contains_key(&id) {
                    unique.insert(id, target);
                }
            }
            if unique.is_empty() {
                if figure_handles().is_empty() {
                    return Ok(1.0);
                }
                #[cfg(any(test, feature = "menu-qualification"))]
                if close_selected_menus(runtime, None, None).await? {
                    return Ok(1.0);
                }
                close_figure_with_builtin("close", None)?;
                retirement.arm();
                return Ok(1.0);
            }
            for target in unique.into_values() {
                #[cfg(any(test, feature = "menu-qualification"))]
                {
                    let receiver = match &target {
                        CloseTarget::Receiver(selection) => Some(selection.receiver()),
                        CloseTarget::Number(_) => None,
                    };
                    if close_selected_menus(runtime, Some(target.handle()), receiver).await? {
                        continue;
                    }
                }
                match target {
                    CloseTarget::Number(handle) => {
                        close_figure_with_builtin("close", Some(handle))?
                    }
                    CloseTarget::Receiver(selection) => {
                        super::state::close_figure_receiver("close", selection.receiver())?
                    }
                };
                retirement.arm();
            }
            Ok(1.0)
        }
        CloseAction::All => {
            let handles = figure_handles();
            if handles.is_empty() {
                return Ok(1.0);
            }
            for handle in handles {
                #[cfg(any(test, feature = "menu-qualification"))]
                if close_selected_menus(runtime, Some(handle), None).await? {
                    continue;
                }
                if close_figure(Some(handle)).is_ok() {
                    retirement.arm();
                }
            }
            Ok(1.0)
        }
    }
}

#[cfg(any(test, feature = "menu-qualification"))]
async fn close_selected_menus(
    runtime: Option<&crate::context::RuntimeContext>,
    handle: Option<FigureHandle>,
    receiver: Option<&runmat_value::GraphicsReceiverRef>,
) -> crate::BuiltinResult<bool> {
    let Some(runtime) = runtime else {
        return Ok(false);
    };
    let receiver = if let Some(receiver) = receiver {
        receiver.clone()
    } else {
        let Some(handle) = handle.or_else(super::state::current_figure_handle_if_exists) else {
            return Ok(false);
        };
        let Some(receiver) = super::state::figure_graphics_receiver(handle).map_err(|source| {
            super::plotting_error_with_source("close", source.to_string(), source)
        })?
        else {
            return Ok(false);
        };
        receiver
    };
    super::state::app_menu::close_owned_figure_menus(runtime, &receiver).await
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
