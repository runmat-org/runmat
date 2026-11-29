use super::*;

#[test]
fn fitlm_table_formula_uses_named_predictors() {
    let table = table_from_columns(
        vec!["A".into(), "B".into(), "Y".into()],
        vec![
            tensor_value(vec![1.0, 2.0, 3.0, 4.0], 4, 1),
            tensor_value(vec![0.0, 1.0, 0.0, 1.0], 4, 1),
            tensor_value(vec![3.0, 7.0, 9.0, 13.0], 4, 1),
        ],
    )
    .unwrap();
    let model = block_on(fitlm_builtin(
        None,
        table,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "Y ~ A + B".into(),
        )]),
    ))
    .unwrap();
    let object = object(model);
    assert_eq!(
        object.properties().get("Formula"),
        Some(&Value::String("Y ~ A + B".into()))
    );
    let names = match object.properties().get("PredictorNames").unwrap() {
        Value::StringArray(array) => array.data(),
        other => panic!("names {other:?}"),
    };
    assert_eq!(names, vec!["A", "B"]);
}

#[test]
fn fitlm_quadratic_adds_square_term() {
    let x = tensor_value(vec![-1.0, 0.0, 1.0, 2.0], 4, 1);
    let y = tensor_value(vec![3.0, 1.0, 3.0, 9.0], 4, 1);
    let model = object(
        block_on(fitlm_builtin(
            None,
            x,
            crate::builtins::common::test_support::builtin_arguments(vec![
                y,
                Value::String("quadratic".into()),
            ]),
        ))
        .unwrap(),
    );
    let coeffs = match model.properties().get("Coefficients").unwrap() {
        Value::Object(object) => table_variables(object).unwrap(),
        other => panic!("coefficients {other:?}"),
    };
    let estimates = tensor(coeffs.fields.get("Estimate").unwrap());
    assert_eq!(estimates.shape(), [3, 1]);
    assert!((estimates.materialize_f64()[0] - 1.0).abs() < 1.0e-10);
    assert!(estimates.materialize_f64()[1].abs() < 1.0e-10);
    assert!((estimates.materialize_f64()[2] - 2.0).abs() < 1.0e-10);
}

#[test]
fn fitlm_omits_nan_rows() {
    let x = tensor_value(vec![0.0, 1.0, f64::NAN, 3.0], 4, 1);
    let y = tensor_value(vec![1.0, 3.0, 5.0, 7.0], 4, 1);
    let model = object(
        block_on(fitlm_builtin(
            None,
            x,
            crate::builtins::common::test_support::builtin_arguments(vec![y]),
        ))
        .unwrap(),
    );
    assert_eq!(
        model.properties().get("NumObservations"),
        Some(&Value::Num(3.0))
    );
}

#[test]
fn predict_confidence_intervals_are_column_major() {
    let x = tensor_value(vec![0.0, 1.0, 2.0, 3.0], 4, 1);
    let y = tensor_value(vec![1.0, 3.1, 4.9, 7.0], 4, 1);
    let model = block_on(fitlm_builtin(
        None,
        x,
        crate::builtins::common::test_support::builtin_arguments(vec![y]),
    ))
    .unwrap();
    let output_count = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let predicted = block_on(predict_builtin(
        model,
        tensor_value(vec![4.0, 5.0], 2, 1),
        Vec::new(),
    ))
    .unwrap();
    drop(output_count);
    let yci = match predicted {
        Value::OutputList(list) => tensor(&list[1]).clone(),
        other => panic!("expected tensor or output list, got {other:?}"),
    };
    assert_eq!(yci.shape(), [2, 2]);
    assert!(yci.materialize_f64()[0] < yci.materialize_f64()[1]);
    assert!(yci.materialize_f64()[2] < yci.materialize_f64()[3]);
    assert!(yci.materialize_f64()[0] < yci.materialize_f64()[2]);
    assert!(yci.materialize_f64()[1] < yci.materialize_f64()[3]);
}

#[test]
fn lime_custom_samples_retain_exact_regression_predictions_without_refitting() {
    use crate::user_functions::test_support::{
        exact_fixture_runtime, exact_local_binding, exact_local_value, rooted_single_value_sequence,
    };
    use std::{
        cell::{Cell, RefCell},
        rc::Rc,
    };

    let runtime = exact_fixture_runtime();
    let _scope = runtime.enter();
    let model = block_on(fitlm_builtin(
        None,
        tensor_value(vec![0.0, 1.0, 2.0, 3.0], 4, 1),
        crate::builtins::common::test_support::builtin_arguments(vec![tensor_value(
            vec![1.0, 3.0, 5.0, 7.0],
            4,
            1,
        )]),
    ))
    .unwrap();
    let binding = exact_local_binding(&runtime, 31_371);
    let handle = exact_local_value("predict_for_lime", binding.clone());
    let calls = Rc::new(Cell::new(0));
    let seen = calls.clone();
    let observed_tables = Rc::new(RefCell::new(Vec::new()));
    let tables = observed_tables.clone();
    let _invoke = crate::user_functions::install_local_bound_function_invoker(Rc::new(
        move |runtime, actual, arguments, outputs, _| {
            assert_eq!(actual, binding);
            assert_eq!(outputs, 1);
            let values = arguments.view();
            assert_eq!(values.len(), 1);
            let inputs = values[0].clone();
            if crate::builtins::table::is_table_value(&inputs) {
                tables.borrow_mut().push(inputs.clone());
            }
            let model = model.clone();
            let seen = seen.clone();
            crate::execution::admit_executable_sequence_with(&runtime, move || async move {
                let empty = crate::builtins::common::test_support::builtin_arguments(Vec::new());
                let output = predict_linear_model_dispatch(model, inputs, empty.view())?;
                let previous = seen.get();
                seen.set(previous + 1);
                if previous == 3 {
                    let mut first_poll = true;
                    return std::future::poll_fn(move |_| {
                        assert!(
                            std::mem::take(&mut first_poll),
                            "a cancelled LIME callback must not be polled again"
                        );
                        std::task::Poll::Pending
                    })
                    .await;
                }
                if previous == 2 {
                    // A row with the right number of elements is not the
                    // documented predictor result for multiple observations.
                    let actual = tensor(&output[0]).materialize_f64();
                    return rooted_single_value_sequence(tensor_value(actual, 1, 3));
                }
                rooted_single_value_sequence(output[0].clone())
            })
        },
    ))
    .unwrap();
    let samples = tensor_value(vec![4.0, 5.0, 6.0], 3, 1);
    let prepare =
        |sample: Value| runtime.prepare_selected_lime_regression_samples(handle.clone(), sample);
    assert!(block_on(prepare(Value::Bool(true)).unwrap()).is_err());
    assert!(block_on(prepare(tensor_value(vec![f64::NAN], 1, 1)).unwrap()).is_err());
    assert_eq!(calls.get(), 0);
    let result = block_on(prepare(samples.clone()).unwrap()).unwrap();
    assert_eq!(result.blackbox_model(), &handle);
    assert!(result.training_data().is_none());
    assert_eq!(result.synthetic_data(), &samples);
    assert_eq!(result.num_synthetic_data(), 3);
    assert_eq!(tensor(result.fitted()).shape(), [3, 1]);
    for (observed, expected) in tensor(result.fitted())
        .materialize_f64()
        .into_iter()
        .zip([9.0, 11.0, 13.0])
    {
        assert!((observed - expected).abs() < 1.0e-10);
    }
    assert_eq!(calls.get(), 1);

    let foreign = exact_fixture_runtime();
    assert!(block_on(result.predict_query(&foreign, Value::Num(7.0))).is_err());
    assert!(block_on(result.query_euclidean_weights(&foreign, Value::Num(5.0), None)).is_err());
    assert!(
        block_on(result.query_euclidean_weights(&runtime, Value::Num(5.0), Some(0.0))).is_err()
    );
    let weights =
        block_on(result.query_euclidean_weights(&runtime, Value::Num(5.0), None)).unwrap();
    assert_eq!(tensor(weights.value()).shape(), [3, 1]);
    let weights = tensor(weights.value()).materialize_f64();
    assert!((weights[0] - (-8.0_f64 / 9.0).exp()).abs() < 1e-14);
    assert_eq!(weights[1], 1.0);
    assert_eq!(weights[0], weights[2]);
    let cancel = runmat_execution::CancellationSource::new();
    let cancelled = runtime.clone().with_cancellation_token(cancel.token());
    cancel.cancel(runmat_execution::CancellationReason::User);
    assert!(block_on(result.query_euclidean_weights(&cancelled, Value::Num(5.0), None)).is_err());
    assert!(block_on(result.predict_query(
        &runtime,
        Value::Tensor(Tensor::from_f32(vec![7.0], vec![1, 1]).unwrap()),
    ))
    .is_err());
    assert_eq!(calls.get(), 1);
    let query = block_on(result.predict_query(&runtime, Value::Num(7.0))).unwrap();
    assert!((tensor(query.value()).materialize_f64()[0] - 15.0).abs() < 1.0e-10);
    assert_eq!(calls.get(), 2);
    let Err(error) = block_on(prepare(samples.clone()).unwrap()) else {
        panic!("a row of predictions must not be accepted as a column");
    };
    assert_eq!(error.identifier(), Some("RunMat:lime:InvalidArgument"));
    assert_eq!(calls.get(), 3);

    let cancel = runmat_execution::CancellationSource::new();
    let cancelled = runtime.clone().with_cancellation_token(cancel.token());
    let pending = cancelled
        .prepare_selected_lime_regression_samples(handle.clone(), samples.clone())
        .unwrap();
    cancel.cancel(runmat_execution::CancellationReason::User);
    assert!(block_on(pending).is_err());
    assert_eq!(calls.get(), 3);

    let cancel = runmat_execution::CancellationSource::new();
    let cancelled = runtime.clone().with_cancellation_token(cancel.token());
    let mut pending = std::pin::pin!(cancelled
        .prepare_selected_lime_regression_samples(handle.clone(), samples)
        .unwrap());
    let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
    for _ in 0..4 {
        assert!(std::future::Future::poll(pending.as_mut(), &mut cx).is_pending());
        if calls.get() == 4 {
            break;
        }
    }
    assert_eq!(calls.get(), 4);
    cancel.cancel(runmat_execution::CancellationReason::User);
    assert!(matches!(
        std::future::Future::poll(pending.as_mut(), &mut cx),
        std::task::Poll::Ready(Err(_))
    ));
    assert_eq!(calls.get(), 4);

    let groups = |labels: &[&str]| {
        let labels = Value::StringArray(
            runmat_value::StringArray::new_2d(
                labels.iter().map(|label| (*label).to_owned()).collect(),
                labels.len(),
                1,
            )
            .unwrap(),
        );
        let args = crate::builtins::common::test_support::builtin_arguments(vec![labels]);
        crate::builtins::table::categorical_from_args(args.view()).unwrap()
    };
    let names = || vec!["x1".into(), "Group".into(), "Region".into()];
    let regions = Value::StringArray(
        runmat_value::StringArray::new_2d(vec!["A".into(), "B".into(), "A".into()], 3, 1).unwrap(),
    );
    let samples = table_from_columns(
        names(),
        vec![
            tensor_value(vec![4.0, 5.0, 6.0], 3, 1),
            groups(&["west", "east", "west"]),
            regions,
        ],
    )
    .unwrap();
    let result = block_on(prepare(samples.clone()).unwrap()).unwrap();
    assert_eq!(result.num_synthetic_data(), 3);
    assert_eq!(result.synthetic_data(), &samples);
    assert_eq!(tensor(result.fitted()).shape(), [3, 1]);
    assert!((tensor(result.fitted()).materialize_f64()[1] - 11.0).abs() < 1.0e-10);

    let query_columns = || vec![Value::Num(7.0), groups(&["east"]), Value::string("B")];
    let query = table_from_columns(names(), query_columns()).unwrap();
    let mut reordered = query_columns();
    reordered.swap(0, 1);
    let mut narrower_numeric_class = query_columns();
    narrower_numeric_class[0] = Value::Tensor(Tensor::from_f32(vec![7.0], vec![1, 1]).unwrap());
    let mut missing = query_columns();
    missing[2] = Value::String(runmat_value::StringElement::missing());
    for invalid in [
        Value::Num(7.0),
        samples.clone(),
        table_from_columns(
            vec!["Group".into(), "x1".into(), "Region".into()],
            reordered,
        )
        .unwrap(),
        table_from_columns(
            vec!["x1".into(), "Renamed".into(), "Region".into()],
            query_columns(),
        )
        .unwrap(),
        table_from_columns(names(), narrower_numeric_class).unwrap(),
        table_from_columns(names(), missing).unwrap(),
    ] {
        assert!(block_on(result.predict_query(&runtime, invalid)).is_err());
    }
    assert_eq!(calls.get(), 5);
    assert_eq!(
        observed_tables.borrow().as_slice(),
        std::slice::from_ref(&samples)
    );

    let prediction = block_on(result.predict_query(&runtime, query.clone())).unwrap();
    assert!((tensor(prediction.value()).materialize_f64()[0] - 15.0).abs() < 1.0e-10);
    assert!(block_on(result.query_euclidean_weights(&runtime, query.clone(), None)).is_err());
    assert_eq!(calls.get(), 6);
    assert_eq!(observed_tables.borrow().as_slice(), [samples, query]);

    let numeric_names = || vec!["x1".into(), "Second".into()];
    let samples = table_from_columns(
        numeric_names(),
        vec![
            tensor_value(vec![4.0, 5.0, 6.0], 3, 1),
            tensor_value(vec![0.0, 2.0, f64::MAX], 3, 1),
        ],
    )
    .unwrap();
    let result = block_on(prepare(samples).unwrap()).unwrap();
    let query = |second| {
        table_from_columns(numeric_names(), vec![Value::Num(5.0), Value::Num(second)]).unwrap()
    };
    let weights =
        block_on(result.query_euclidean_weights(&runtime, query(2.0), Some(1.0))).unwrap();
    let weights = tensor(weights.value()).materialize_f64();
    // Two predictors: squared distances [5, 0, MAX²] are divided by
    // p=2 before the Gaussian. A very far sample can legitimately weigh 0.
    assert!((weights[0] - (-1.25_f64).exp()).abs() < 1e-14);
    assert_eq!(weights[1], 1.0);
    assert_eq!(weights[2], 0.0);
    let weights =
        block_on(result.query_euclidean_weights(&runtime, query(-f64::MAX), Some(f64::MAX)))
            .unwrap();
    let weights = tensor(weights.value()).materialize_f64();
    // MAX - (-MAX) and sqrt(p)*MAX each overflow as separate f64
    // operations, but the normalized distance is exactly sqrt(2).
    assert!((weights[2] - (-1.0_f64).exp()).abs() < 1e-14);
    assert_eq!(calls.get(), 7, "weighting never replays the black box");

    // The generated branch retains the original observations and draws one
    // complete batch from this Runtime's existing normal stream.
    use crate::builtins::common::random;
    use runmat_accelerate_api::CovNormalization::Unbiased;
    let x = Value::Tensor(Tensor::from_f32(vec![4.0, 5.0, 6.0], vec![3, 1]).unwrap());
    let generate = |context: &crate::context::RuntimeContext, input, count| {
        context.prepare_selected_lime_global_regression_samples(
            handle.clone(),
            input,
            count,
            Unbiased,
        )
    };
    let snapshot = |owner| {
        let mut turn = random::try_acquire_turn(Some(owner), "lime").unwrap();
        random::snapshot_in_turn(&mut turn).unwrap()
    };
    let seed = || {
        let mut turn = random::try_acquire_turn(Some(&runtime), "lime").unwrap();
        random::set_seed_in_turn(&mut turn, 817).unwrap();
    };
    seed();
    let before = snapshot(&runtime);
    let foreign_before = snapshot(&foreign);
    assert!(generate(&runtime, x.clone(), Some(0)).is_err());
    assert!(generate(&runtime, x.clone(), Some(usize::MAX)).is_err());
    assert!(block_on(generate(&foreign, x.clone(), Some(8)).unwrap()).is_err());
    assert!(block_on(
        generate(&runtime, tensor_value(vec![0.0, f64::NAN], 2, 1), Some(8),).unwrap()
    )
    .is_err());
    let cancel = runmat_execution::CancellationSource::new();
    let cancelled = runtime.clone().with_cancellation_token(cancel.token());
    let pending = generate(&cancelled, x.clone(), Some(8)).unwrap();
    cancel.cancel(runmat_execution::CancellationReason::User);
    assert!(block_on(pending).is_err());
    assert_eq!(calls.get(), 7);
    assert_eq!(snapshot(&runtime), before);
    assert_eq!(snapshot(&foreign), foreign_before);

    let generated = block_on(generate(&runtime, x.clone(), Some(8)).unwrap()).unwrap();
    assert_eq!(generated.training_data(), Some(&x));
    assert_eq!(generated.num_synthetic_data(), 8);
    assert_ne!(snapshot(&runtime), before);
    assert_eq!(snapshot(&foreign), foreign_before);
    let samples = tensor(generated.synthetic_data());
    assert_eq!(samples.shape(), [8, 1]);
    assert_eq!(samples.numeric_dtype(), runmat_value::NumericDType::F32);
    let samples = samples.materialize_f64();
    assert!(samples.windows(2).any(|pair| pair[0] != pair[1]));
    for (sample, prediction) in samples
        .into_iter()
        .zip(tensor(generated.fitted()).materialize_f64())
    {
        assert!((prediction - (1.0 + 2.0 * sample)).abs() < 1e-9);
    }
    assert_eq!(calls.get(), 8, "one prediction for the generated batch");

    seed();
    let replay = block_on(generate(&runtime, x.clone(), Some(8)).unwrap()).unwrap();
    assert_eq!(replay.synthetic_data(), generated.synthetic_data());
    assert_eq!(replay.fitted(), generated.fitted());
    let before_selection = snapshot(&runtime);
    let query = Value::Tensor(Tensor::from_f32(vec![5.0], vec![1, 1]).unwrap());
    let ranked =
        block_on(replay.select_query_regression_predictors(&runtime, query, None, 1)).unwrap();
    assert_eq!(ranked.ranked_predictors().collect::<Vec<_>>(), [(0, None)]);
    assert_eq!(calls.get(), 9, "selection does not call the black box");
    assert_eq!(
        snapshot(&runtime),
        before_selection,
        "selection does not draw"
    );
    let default = block_on(generate(&runtime, x, None).unwrap()).unwrap();
    assert_eq!(default.num_synthetic_data(), 5000);
    assert_eq!(calls.get(), 10);

    let columns = table_from_columns(
        vec!["x1".into(), "Distractor".into(), "Duplicate".into()],
        vec![
            tensor_value(vec![4.0, 5.0, 6.0], 3, 1),
            tensor_value(vec![0.0, 1.0, 0.0], 3, 1),
            tensor_value(vec![4.0, 5.0, 6.0], 3, 1),
        ],
    )
    .unwrap();
    let result = block_on(prepare(columns).unwrap()).unwrap();
    let query = table_from_columns(
        vec!["x1".into(), "Distractor".into(), "Duplicate".into()],
        vec![Value::Num(5.0), Value::Num(1.0), Value::Num(5.0)],
    )
    .unwrap();
    let ranked =
        block_on(result.select_query_regression_predictors(&runtime, query.clone(), None, 3))
            .unwrap();
    assert_eq!(
        ranked.ranked_predictors().collect::<Vec<_>>(),
        [(0, Some("x1"))]
    );
    assert!(
        block_on(result.select_query_regression_predictors(&foreign, query.clone(), None, 3,))
            .is_err()
    );
    assert!(
        block_on(result.select_query_regression_predictors(&runtime, query.clone(), None, 0,))
            .is_err()
    );
    assert!(block_on(result.select_query_regression_predictors(
        &cancelled,
        query.clone(),
        None,
        3,
    ))
    .is_err());
    assert_eq!(
        calls.get(),
        11,
        "feature selection never replays the black box"
    );

    let fit = |context: &crate::context::RuntimeContext, penalty| {
        block_on(result.fit_query_regression_least_squares_ridge(
            context,
            query.clone(),
            None,
            3,
            penalty,
        ))
    };
    assert!(fit(&foreign, 0.5).is_err());
    assert!(fit(&cancelled, 0.5).is_err());
    assert!(fit(&runtime, 0.0).is_err());
    assert_eq!(calls.get(), 11);
    let result = fit(&runtime, 0.5).unwrap();
    assert_eq!(result.query_point(), &query);
    assert_eq!(
        result.selection().ranked_predictors().collect::<Vec<_>>(),
        [(0, Some("x1"))],
    );
    let model = result.simple_model();
    assert_eq!(model.lambda(), 0.5);
    // Three original features set the Gaussian width; the joint fit uses
    // only x1. The penalty acts on the unstandardized coefficient.
    let w = (-8.0_f64 / 9.0).exp();
    let variance = 2.0 * w / (1.0 + 2.0 * w);
    let coefficient = (2.0 * variance) / (variance + 0.5);
    assert_eq!(model.beta().len(), 1);
    assert!((model.beta()[0] - coefficient).abs() < 1.0e-10);
    assert!((model.bias() - (11.0 - 5.0 * coefficient)).abs() < 1.0e-10);
    assert!((model.predict_row(&[6.0]).unwrap() - (11.0 + coefficient)).abs() < 1.0e-10);
    assert!(model.predict_row(&[6.0, 3.0, 6.0]).is_err());
    assert!((result.simple_model_fitted() - 11.0).abs() < 1.0e-10);
    assert!((tensor(result.blackbox_fitted()).materialize_f64()[0] - 11.0).abs() < 1.0e-10);
    assert_eq!(
        calls.get(),
        12,
        "only the exact retained query is evaluated"
    );
}

#[test]
fn fitlm_formula_no_intercept_and_intercept_only_are_supported() {
    let table = table_from_columns(
        vec!["A".into(), "Y".into()],
        vec![
            tensor_value(vec![1.0, 2.0, 3.0], 3, 1),
            tensor_value(vec![2.0, 4.0, 6.0], 3, 1),
        ],
    )
    .unwrap();
    let no_intercept = object(
        block_on(fitlm_builtin(
            None,
            table.clone(),
            crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
                "Y ~ A - 1".into(),
            )]),
        ))
        .unwrap(),
    );
    let coeffs = match no_intercept.properties().get("Coefficients").unwrap() {
        Value::Object(object) => table_variables(object).unwrap(),
        other => panic!("coefficients {other:?}"),
    };
    let estimates = tensor(coeffs.fields.get("Estimate").unwrap());
    assert_eq!(estimates.shape(), [1, 1]);
    assert!((estimates.materialize_f64()[0] - 2.0).abs() < 1.0e-10);

    let intercept_only = object(
        block_on(fitlm_builtin(
            None,
            table,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
                "Y ~ 1".into(),
            )]),
        ))
        .unwrap(),
    );
    let coeffs = match intercept_only.properties().get("Coefficients").unwrap() {
        Value::Object(object) => table_variables(object).unwrap(),
        other => panic!("coefficients {other:?}"),
    };
    let estimates = tensor(coeffs.fields.get("Estimate").unwrap());
    assert_eq!(estimates.shape(), [1, 1]);
    assert!((estimates.materialize_f64()[0] - 4.0).abs() < 1.0e-10);
}

#[test]
fn intercept_only_table_model_predicts_one_value_per_table_row() {
    let train = table_from_columns(
        vec!["A".into(), "Y".into()],
        vec![
            tensor_value(vec![1.0, 2.0, 3.0], 3, 1),
            tensor_value(vec![2.0, 4.0, 6.0], 3, 1),
        ],
    )
    .unwrap();
    let model = block_on(fitlm_builtin(
        None,
        train,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "Y ~ 1".into(),
        )]),
    ))
    .unwrap();
    let xnew = table_from_columns(
        vec!["A".into(), "Y".into()],
        vec![
            tensor_value(vec![10.0, 20.0], 2, 1),
            tensor_value(vec![0.0, 0.0], 2, 1),
        ],
    )
    .unwrap();
    let predicted = block_on(predict_builtin(model, xnew, Vec::new())).unwrap();
    let yhat = tensor(&predicted);
    assert_eq!(yhat.shape(), [2, 1]);
    assert_eq!(yhat.materialize_f64(), vec![4.0, 4.0]);
}

#[test]
fn predict_rejects_unsupported_simultaneous_intervals() {
    let x = tensor_value(vec![0.0, 1.0, 2.0, 3.0], 4, 1);
    let y = tensor_value(vec![1.0, 3.0, 5.0, 7.0], 4, 1);
    let model = block_on(fitlm_builtin(
        None,
        x,
        crate::builtins::common::test_support::builtin_arguments(vec![y]),
    ))
    .unwrap();
    let err = block_on(predict_builtin(
        model,
        tensor_value(vec![4.0], 1, 1),
        vec![Value::from("Simultaneous"), Value::Bool(true)],
    ))
    .unwrap_err();
    assert!(err.message.contains("Simultaneous=true"));
}

#[test]
fn fitlm_matrix_rejects_table_only_options_and_bad_varnames() {
    let x = tensor_value(vec![0.0, 1.0, 2.0, 3.0], 4, 1);
    let y = tensor_value(vec![1.0, 3.0, 5.0, 7.0], 4, 1);
    let err = block_on(fitlm_builtin(
        None,
        x.clone(),
        crate::builtins::common::test_support::builtin_arguments(vec![
            y.clone(),
            Value::from("ResponseVar"),
            Value::String("Y".into()),
        ]),
    ))
    .unwrap_err();
    assert!(err.message.contains("ResponseVar"));

    let err = block_on(fitlm_builtin(
        None,
        x.clone(),
        crate::builtins::common::test_support::builtin_arguments(vec![
            y.clone(),
            Value::from("PredictorVars"),
            Value::String("X".into()),
        ]),
    ))
    .unwrap_err();
    assert!(err.message.contains("PredictorVars"));

    let err = block_on(fitlm_builtin(
        None,
        x,
        crate::builtins::common::test_support::builtin_arguments(vec![
            y,
            Value::from("VarNames"),
            Value::StringArray(StringArray::new(vec!["only_x".into()], vec![1, 1]).unwrap()),
        ]),
    ))
    .unwrap_err();
    assert!(err.message.contains("VarNames"));
}

#[test]
fn coefficients_table_exposes_row_names() {
    let x = tensor_value(vec![0.0, 1.0, 2.0, 3.0], 4, 1);
    let y = tensor_value(vec![1.0, 3.0, 5.0, 7.0], 4, 1);
    let model = object(
        block_on(fitlm_builtin(
            None,
            x,
            crate::builtins::common::test_support::builtin_arguments(vec![y]),
        ))
        .unwrap(),
    );
    let coeffs = match model.properties().get("Coefficients").unwrap() {
        Value::Object(object) => object,
        other => panic!("coefficients {other:?}"),
    };
    let props = match coeffs.properties().get("Properties").unwrap() {
        Value::Struct(props) => props,
        other => panic!("properties {other:?}"),
    };
    match props.fields.get("RowNames").unwrap() {
        Value::StringArray(array) => {
            assert_eq!(array.data(), vec!["(Intercept)", "x1"]);
            assert_eq!(array.shape, vec![2, 1]);
        }
        other => panic!("row names {other:?}"),
    }
}

#[test]
fn fitlm_accepts_exclude_indices_and_table_weight_variable() {
    let x = tensor_value(vec![0.0, 1.0, 2.0, 3.0], 4, 1);
    let y = tensor_value(vec![100.0, 3.0, 5.0, 7.0], 4, 1);
    let model = object(
        block_on(fitlm_builtin(
            None,
            x,
            crate::builtins::common::test_support::builtin_arguments(vec![
                y,
                Value::from("Exclude"),
                tensor_value(vec![1.0], 1, 1),
            ]),
        ))
        .unwrap(),
    );
    assert_eq!(
        model.properties().get("NumObservations"),
        Some(&Value::Num(3.0))
    );

    let table = table_from_columns(
        vec!["A".into(), "Y".into(), "W".into()],
        vec![
            tensor_value(vec![0.0, 1.0, 2.0, 3.0], 4, 1),
            tensor_value(vec![1.0, 3.0, 5.0, 7.0], 4, 1),
            tensor_value(vec![1.0, 1.0, 1.0, 1.0], 4, 1),
        ],
    )
    .unwrap();
    let weighted = object(
        block_on(fitlm_builtin(
            None,
            table,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::String("Y ~ A".into()),
                Value::from("Weights"),
                Value::String("W".into()),
            ]),
        ))
        .unwrap(),
    );
    assert_eq!(
        weighted.properties().get("NumPredictors"),
        Some(&Value::Num(1.0))
    );
}
