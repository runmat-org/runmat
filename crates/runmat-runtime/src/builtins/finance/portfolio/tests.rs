use super::*;
use crate::context::{
    host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
    RuntimeParallelService, RuntimeServicePorts,
};
use crate::object::indexing::{ObjectSubscript, ObjectSubscriptPath};
use futures::executor::block_on;
use runmat_value::{CharArray, ObjectInstance};
use std::rc::Rc;

fn run(runtime: &RuntimeContext, args: &[Value]) -> BuiltinResult<RootedValue> {
    block_on(construct(runtime, FunctionArgumentView::from_slice(args)))
}

fn assign_member(
    runtime: &RuntimeContext,
    model: &Value,
    name: &str,
    value: Value,
) -> BuiltinResult<RootedValue> {
    let path =
        ObjectSubscriptPath::single_in_context(Some(runtime), ObjectSubscript::member(name))?;
    block_on(crate::object::protocol::assign_subscript_path_in_context(
        runtime,
        model.clone(),
        path,
        vec![value],
        None,
    ))
}

fn set_assets(runtime: &RuntimeContext, args: &[Value]) -> BuiltinResult<RootedValue> {
    block_on(asset_names::set_asset_list(
        runtime,
        FunctionArgumentView::from_slice(args),
    ))
}

fn set_defaults(runtime: &RuntimeContext, args: &[Value]) -> BuiltinResult<RootedValue> {
    block_on(box_budget::set_default_constraints(
        runtime,
        FunctionArgumentView::from_slice(args),
    ))
}

fn set_budget(runtime: &RuntimeContext, args: &[Value]) -> BuiltinResult<RootedValue> {
    box_budget::set_budget(runtime, FunctionArgumentView::from_slice(args))
}

fn set_bounds(runtime: &RuntimeContext, args: &[Value]) -> BuiltinResult<RootedValue> {
    block_on(bounds::set_bounds(
        runtime,
        FunctionArgumentView::from_slice(args),
    ))
}

fn set_moments(runtime: &RuntimeContext, args: &[Value]) -> BuiltinResult<RootedValue> {
    block_on(moments::set(
        runtime,
        FunctionArgumentView::from_slice(args),
    ))
}

fn set_costs(runtime: &RuntimeContext, args: &[Value]) -> BuiltinResult<RootedValue> {
    block_on(costs::set(runtime, FunctionArgumentView::from_slice(args)))
}

fn set_init_port(runtime: &RuntimeContext, args: &[Value]) -> BuiltinResult<RootedValue> {
    block_on(costs::set_init_port(
        runtime,
        FunctionArgumentView::from_slice(args),
    ))
}

fn set_groups(runtime: &RuntimeContext, args: &[Value]) -> BuiltinResult<RootedValue> {
    block_on(groups::set(runtime, FunctionArgumentView::from_slice(args)))
}

fn set_turnover(runtime: &RuntimeContext, args: &[Value]) -> BuiltinResult<RootedValue> {
    block_on(turnover::set(
        runtime,
        FunctionArgumentView::from_slice(args),
    ))
}

fn measure(
    runtime: &RuntimeContext,
    model: &RootedValue,
    weights: &Value,
    method: evaluation::Measure,
    outputs: usize,
) -> BuiltinResult<[Option<RootedValue>; 2]> {
    let args = [model.value().clone(), weights.clone()];
    block_on(evaluation::evaluate(
        runtime,
        FunctionArgumentView::from_slice(&args),
        method,
        outputs,
    ))
}

fn set_linear(
    runtime: &RuntimeContext,
    args: &[Value],
    kind: linear::Kind,
) -> BuiltinResult<RootedValue> {
    block_on(linear::set(
        runtime,
        FunctionArgumentView::from_slice(args),
        kind,
    ))
}

fn add_linear(
    runtime: &RuntimeContext,
    args: &[Value],
    kind: linear::Kind,
) -> BuiltinResult<RootedValue> {
    block_on(linear::add(
        runtime,
        FunctionArgumentView::from_slice(args),
        kind,
    ))
}

fn object(result: &RootedValue) -> &ObjectInstance {
    let Value::Object(object) = result.value() else {
        panic!("typed Portfolio object");
    };
    assert!(object.class_name().is(standard::PORTFOLIO));
    assert!(object.is_authored_portfolio());
    object
}

fn expect_tensor(object: &ObjectInstance, key: &str, shape: [usize; 2], data: &[f64]) {
    let Some(Value::Tensor(tensor)) = object.property(key) else {
        panic!("missing numeric property {key}");
    };
    assert_eq!(tensor.shape(), shape);
    assert_eq!(tensor.as_f64_slice().unwrap(), data);
}

fn tensor(shape: [usize; 2], data: &[f64]) -> Value {
    Value::Tensor(Tensor::new(data.to_vec(), shape.to_vec()).unwrap())
}

fn expect_bound_types<'a>(model: &'a RootedValue, labels: &[&str]) -> &'a ObjectInstance {
    let Some(Value::Object(types)) = object(model).property("BoundType") else {
        panic!("expected a categorical BoundType column");
    };
    assert!(types.is_class(runmat_types::standard::CATEGORICAL));
    let view = crate::builtins::table::categorical_label_view(types).unwrap();
    assert_eq!(view.shape(), [labels.len(), 1]);
    for (index, label) in labels.iter().enumerate() {
        assert_eq!(view.observation_label_at(index).unwrap(), Some(*label));
    }
    types
}

fn receiver_args(model: &RootedValue) -> FunctionArgumentView<'_> {
    FunctionArgumentView::from_slice(std::slice::from_ref(model.value()))
}

#[test]
fn selected_portfolio_calls_use_constructor_and_rooted_method_output_prefixes() {
    use crate::dispatcher::{
        call_builtin_sequence_async_in_context, call_builtin_sequence_async_with_outputs_in_context,
    };
    use runmat_builtins::PortfolioCall;

    #[cfg(not(feature = "portfolio-qualification"))]
    struct ScopedPortfolio;
    #[cfg(not(feature = "portfolio-qualification"))]
    impl crate::context::RuntimeBuiltinService for ScopedPortfolio {
        fn bindings_by_name(&self, name: &str) -> Vec<crate::builtin::RuntimeBuiltinBinding> {
            PortfolioCall::STAGED
                .into_iter()
                .filter(|call| call.identity().name == name)
                .map(invocation::staged_binding)
                .collect()
        }
    }

    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let unselected = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger))));
    #[cfg(not(feature = "portfolio-qualification"))]
    let runtime = unselected.clone().with_service_ports(
        unselected
            .service_ports()
            .clone()
            .with_builtin(Rc::new(ScopedPortfolio)),
    );
    #[cfg(feature = "portfolio-qualification")]
    let runtime = super::qualification::qualify_portfolio(&unselected).unwrap();
    let constructor = PortfolioCall::Constructor.identity().name;
    let original = block_on(call_builtin_sequence_async_in_context(
        &runtime,
        constructor,
        &[
            Value::string("MEAN"),
            tensor([1, 2], &[0.25, 0.5]),
            Value::string("CoVaR"),
            Value::Num(1.0),
            Value::string("budget"),
            Value::Num(1.0),
        ],
    ))
    .unwrap()
    .try_into_single()
    .unwrap();
    let copy = block_on(call_builtin_sequence_async_in_context(
        &runtime,
        constructor,
        &[
            original.value().clone(),
            Value::string("LowerBudget"),
            Value::Num(0.5),
        ],
    ))
    .unwrap()
    .try_into_single()
    .unwrap();
    let read = |call: PortfolioCall, receiver: &RootedValue, count| {
        block_on(call_builtin_sequence_async_with_outputs_in_context(
            &runtime,
            call.identity().name,
            std::slice::from_ref(receiver.value()),
            count,
        ))
    };
    for count in 0..=2 {
        let budget = read(PortfolioCall::GetBudget, &copy, count).unwrap();
        assert_eq!(
            budget.value().as_slice(),
            &[Value::Num(0.5), Value::Num(1.0)][..count]
        );
    }
    let budget = read(PortfolioCall::GetBudget, &original, 2).unwrap();
    assert_eq!(
        budget.value().as_slice(),
        &[Value::Num(1.0), Value::Num(1.0)]
    );
    let moments = read(PortfolioCall::GetAssetMoments, &copy, 2).unwrap();
    assert!(moments.value().has_retained_output_claim());
    assert_eq!(
        moments.value().as_slice(),
        &[
            object(&original).property("AssetMean").unwrap().clone(),
            object(&original).property("AssetCovar").unwrap().clone(),
        ],
    );
    assert_eq!(
        read(PortfolioCall::GetBudget, &copy, 3)
            .unwrap_err()
            .identifier(),
        Some("RunMat:Portfolio:TooManyOutputs"),
    );
    let supplied = [original.value().clone(), tensor([2, 2], &[1., 0., 0., 0.5])];
    let observed = |call: PortfolioCall, count| {
        block_on(call_builtin_sequence_async_with_outputs_in_context(
            &runtime,
            call.identity().name,
            &supplied,
            count,
        ))
    };
    let pair = observed(PortfolioCall::EstimatePortMoments, 2).unwrap();
    assert!(pair.value().has_retained_output_claim());
    let values = pair.value().as_slice();
    assert!(matches!(&values[0], Value::Tensor(value)
        if value.shape() == [2, 1] && value.as_f64_slice() == Some(&[1., 0.5][..])));
    assert!(matches!(&values[1], Value::Tensor(value)
        if value.shape() == [2, 1] && value.as_f64_slice() == Some(&[0.25, 0.25][..])));
    assert_eq!(
        observed(PortfolioCall::EstimatePortMoments, 1)
            .unwrap()
            .value()
            .as_slice(),
        &values[..1],
    );
    assert_eq!(
        observed(PortfolioCall::EstimatePortRisk, 1)
            .unwrap()
            .value()
            .as_slice(),
        &values[..1],
    );
    assert_eq!(
        observed(PortfolioCall::EstimatePortReturn, 1)
            .unwrap()
            .value()
            .as_slice(),
        &values[1..],
    );
    assert!(observed(PortfolioCall::EstimatePortMoments, 0)
        .unwrap()
        .value()
        .as_slice()
        .is_empty());
    assert_eq!(
        observed(PortfolioCall::EstimatePortRisk, 2)
            .unwrap_err()
            .identifier(),
        Some("RunMat:Portfolio:TooManyOutputs"),
    );
    assert_eq!(
        read(PortfolioCall::EstimateFrontierLimits, &original, 3)
            .unwrap_err()
            .identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence"),
        "selected compiled dispatch must not run an unbounded solver on a finite host",
    );

    let empty = block_on(call_builtin_sequence_async_in_context(
        &runtime,
        constructor,
        &[],
    ))
    .unwrap()
    .try_into_single()
    .unwrap();
    expect_tensor(object(&empty), "NumAssets", [0, 0], &[]);
    let fake =
        Value::Object(runmat_value::UnboundedObjectBuilder::new(standard::PORTFOLIO).finish());
    assert!(
        block_on(call_builtin_sequence_async_with_outputs_in_context(
            &runtime,
            PortfolioCall::GetBudget.identity().name,
            &[fake],
            1,
        ))
        .is_err()
    );

    assert!(runmat_builtins::standard_class_declaration(&standard::PORTFOLIO.owned()).is_none());
    for call in PortfolioCall::STAGED {
        let name = call.identity().name;
        assert!(!runmat_builtins::builtin_name_is_known(name));
        assert!(
            crate::dispatcher::observe_builtin_dispatch_target(&unselected, name, &[])
                .unwrap()
                .is_none()
        );
    }
}

#[test]
fn empty_authored_and_copy_portfolios_keep_their_own_dimensions_and_data() {
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let empty = run(&runtime, &[]).unwrap();
    expect_tensor(object(&empty), "NumAssets", [0, 0], &[]);
    expect_tensor(object(&empty), "AssetCovar", [0, 0], &[]);
    expect_tensor(object(&empty), "AssetList", [0, 0], &[]);
    let membership = Value::LogicalArray(
        runmat_value::LogicalArray::new(vec![1, 0, 0, 1, 1, 0], vec![2, 3]).unwrap(),
    );
    let grouped = set_groups(
        &runtime,
        &[
            empty.value().clone(),
            membership.clone(),
            Value::Num(0.),
            tensor([1, 2], &[0.75, f64::INFINITY]),
        ],
    )
    .unwrap();
    expect_tensor(object(&empty), "GroupMatrix", [0, 0], &[]);
    assert_eq!(
        object(&grouped).property("NumAssets"),
        Some(&Value::Num(3.))
    );
    expect_tensor(
        object(&grouped),
        "GroupMatrix",
        [2, 3],
        &[1., 0., 0., 1., 1., 0.],
    );
    expect_tensor(object(&grouped), "LowerGroup", [2, 1], &[0., 0.]);
    expect_tensor(
        object(&grouped),
        "UpperGroup",
        [2, 1],
        &[0.75, f64::INFINITY],
    );
    let projected = groups::get(&runtime, receiver_args(&grouped), 3).unwrap();
    for (output, property) in projected
        .iter()
        .zip(["GroupMatrix", "LowerGroup", "UpperGroup"])
    {
        assert_eq!(
            output.as_ref().map(RootedValue::value),
            object(&grouped).property(property)
        );
    }
    let [matrix, lower, upper] = groups::get(&runtime, receiver_args(&grouped), 1).unwrap();
    assert!(matrix.is_some() && lower.is_none() && upper.is_none());
    assert!(groups::get(&runtime, receiver_args(&grouped), 4).is_err());
    let constructed = run(
        &runtime,
        &[
            Value::string("group"),
            membership,
            Value::string("UpperGroup"),
            Value::Num(0.5),
        ],
    )
    .unwrap();
    expect_tensor(object(&constructed), "UpperGroup", [2, 1], &[0.5; 2]);
    let sparse =
        runmat_value::SparseTensor::new_logical(1, 3, vec![0, 1, 1, 2], vec![0, 0]).unwrap();
    let sparse_group = set_groups(
        &runtime,
        &[
            empty.value().clone(),
            Value::SparseTensor(sparse),
            Value::Num(f64::NEG_INFINITY),
        ],
    )
    .unwrap();
    let Some(Value::SparseTensor(matrix)) = object(&sparse_group).property("GroupMatrix") else {
        panic!("logical CSC GroupMatrix must remain sparse");
    };
    assert_eq!(matrix.as_f64_slice(), Some(&[1., 1.][..]));
    assert_eq!(&matrix.col_ptrs[..], &[0, 1, 1, 2]);
    expect_tensor(object(&sparse_group), "UpperGroup", [0, 0], &[]);
    let add = [
        constructed.value().clone(),
        Value::SparseTensor(matrix.clone()),
        Value::Num(0.25),
    ];
    let appended = block_on(groups::add(
        &runtime,
        FunctionArgumentView::from_slice(&add),
    ))
    .unwrap();
    let Some(Value::SparseTensor(stacked)) = object(&appended).property("GroupMatrix") else {
        panic!("appending a sparse group must retain sparse coefficients");
    };
    assert_eq!((stacked.rows, stacked.cols), (3, 3));
    assert_eq!(&stacked.col_ptrs[..], &[0, 2, 3, 5]);
    assert_eq!(&stacked.row_indices[..], &[0, 2, 1, 0, 2]);
    assert_eq!(stacked.as_f64_slice(), Some(&[1.; 5][..]));
    expect_tensor(
        object(&appended),
        "LowerGroup",
        [3, 1],
        &[f64::NEG_INFINITY, f64::NEG_INFINITY, 0.25],
    );
    expect_tensor(
        object(&appended),
        "UpperGroup",
        [3, 1],
        &[0.5, 0.5, f64::INFINITY],
    );
    let cleared_group = set_groups(
        &runtime,
        &[
            grouped.value().clone(),
            tensor([0, 0], &[]),
            tensor([0, 0], &[]),
            tensor([0, 0], &[]),
        ],
    )
    .unwrap();
    expect_tensor(object(&cleared_group), "GroupMatrix", [0, 0], &[]);
    assert_eq!(
        object(&cleared_group).property("NumAssets"),
        Some(&Value::Num(3.))
    );
    assert!(set_groups(
        &runtime,
        &[
            grouped.value().clone(),
            tensor([1, 2], &[1., 0.]),
            Value::Num(0.),
            tensor([0, 0], &[])
        ]
    )
    .is_err());
    assert!(set_groups(
        &runtime,
        &[
            grouped.value().clone(),
            tensor([1, 3], &[1., 0., 1.]),
            Value::Num(1.),
            Value::Num(0.)
        ]
    )
    .is_err());
    let held = set_init_port(
        &runtime,
        &[empty.value().clone(), tensor([1, 2], &[0.75, -0.25])],
    )
    .unwrap();
    assert_eq!(object(&held).property("NumAssets"), Some(&Value::Num(2.)));
    expect_tensor(object(&held), "InitPort", [2, 1], &[0.75, -0.25]);
    let one = set_init_port(&runtime, &[empty.value().clone(), Value::Num(0.5)]).unwrap();
    expect_tensor(object(&one), "InitPort", [1, 1], &[0.5]);
    let expanded_holdings = set_init_port(
        &runtime,
        &[empty.value().clone(), Value::Num(0.25), Value::Num(4.)],
    )
    .unwrap();
    expect_tensor(object(&expanded_holdings), "InitPort", [4, 1], &[0.25; 4]);
    let cleared_holdings =
        set_init_port(&runtime, &[held.value().clone(), tensor([0, 0], &[])]).unwrap();
    assert_eq!(
        object(&cleared_holdings).property("NumAssets"),
        Some(&Value::Num(2.))
    );
    expect_tensor(object(&cleared_holdings), "InitPort", [0, 0], &[]);
    expect_tensor(object(&held), "InitPort", [2, 1], &[0.75, -0.25]);
    for invalid in [
        tensor([2, 2], &[0.; 4]),
        tensor([1, 3], &[0.; 3]),
        Value::Num(f64::NAN),
    ] {
        assert!(set_init_port(&runtime, &[held.value().clone(), invalid]).is_err());
    }
    assert!(set_init_port(
        &runtime,
        &[held.value().clone(), Value::Num(0.5), Value::Num(3.)],
    )
    .is_err());
    let expanded = set_moments(
        &runtime,
        &[
            empty.value().clone(),
            Value::Num(0.125),
            Value::Num(0.25),
            Value::Num(2.),
        ],
    )
    .unwrap();
    expect_tensor(object(&expanded), "AssetMean", [2, 1], &[0.125; 2]);
    expect_tensor(
        object(&expanded),
        "AssetCovar",
        [2, 2],
        &[0.25, 0., 0., 0.25],
    );
    expect_tensor(object(&empty), "NumAssets", [0, 0], &[]);
    expect_tensor(object(&empty), "BoundType", [0, 0], &[]);
    let single = set_defaults(&runtime, &[empty.value().clone()]).unwrap();
    assert_eq!(object(&single).property("NumAssets"), Some(&Value::Num(1.)));
    expect_tensor(object(&single), "LowerBound", [1, 1], &[0.]);
    expect_bound_types(&single, &["simple"]);
    let scalar = set_bounds(&runtime, &[empty.value().clone(), Value::Num(0.25)]).unwrap();
    assert_eq!(object(&scalar).property("NumAssets"), Some(&Value::Num(1.)));
    expect_tensor(object(&scalar), "LowerBound", [1, 1], &[0.25]);
    expect_tensor(object(&scalar), "UpperBound", [0, 0], &[]);
    let lower_only = set_bounds(
        &runtime,
        &[
            empty.value().clone(),
            Value::Num(-0.25),
            Value::string("NumAssets"),
            Value::Num(2.),
            Value::string("BoundType"),
            Value::string("simple"),
        ],
    )
    .unwrap();
    expect_tensor(object(&lower_only), "LowerBound", [2, 1], &[-0.25; 2]);
    expect_tensor(object(&lower_only), "UpperBound", [0, 0], &[]);
    expect_bound_types(&lower_only, &["simple", "simple"]);
    let reversed = set_bounds(
        &runtime,
        &[
            empty.value().clone(),
            tensor([1, 2], &[0.75, 0.5]),
            tensor([2, 1], &[0.25, 0.125]),
        ],
    )
    .unwrap();
    let reversed_object = object(&reversed);
    assert_eq!(reversed_object.property("NumAssets"), Some(&Value::Num(2.)));
    expect_tensor(reversed_object, "LowerBound", [2, 1], &[0.25, 0.125]);
    expect_tensor(reversed_object, "UpperBound", [2, 1], &[0.75, 0.5]);
    let updated = set_bounds(&runtime, &[reversed.value().clone(), Value::Num(0.)]).unwrap();
    expect_tensor(object(&updated), "LowerBound", [2, 1], &[0., 0.]);
    let Some(Value::Tensor(old_upper)) = reversed_object.property("UpperBound") else {
        panic!("authored upper bound");
    };
    let Some(Value::Tensor(kept_upper)) = object(&updated).property("UpperBound") else {
        panic!("omitted upper bound stays authored");
    };
    assert_eq!(
        old_upper.as_f64_slice().unwrap().as_ptr(),
        kept_upper.as_f64_slice().unwrap().as_ptr()
    );
    expect_tensor(reversed_object, "LowerBound", [2, 1], &[0.25, 0.125]);

    let cleared_upper = set_bounds(
        &runtime,
        &[
            updated.value().clone(),
            Value::Num(0.1),
            tensor([0, 0], &[]),
            Value::string("BoundType"),
            tensor([0, 0], &[]),
        ],
    )
    .unwrap();
    expect_tensor(object(&cleared_upper), "LowerBound", [2, 1], &[0.1; 2]);
    expect_tensor(object(&cleared_upper), "UpperBound", [0, 0], &[]);
    expect_tensor(object(&cleared_upper), "BoundType", [0, 0], &[]);

    let bound_types = |other: &str| {
        Value::StringArray(
            runmat_value::StringArray::new(vec!["Simple".to_owned(), other.to_owned()], vec![2, 1])
                .unwrap(),
        )
    };
    let cell_types = Value::Cell(
        runmat_value::CellArray::new(
            ["SIMPLE", "simple"]
                .into_iter()
                .map(|name| Value::CharArray(CharArray::new_row(name)))
                .collect(),
            1,
            2,
        )
        .unwrap(),
    );
    for bound_type in [bound_types("simple"), cell_types] {
        let upper_only = set_bounds(
            &runtime,
            &[
                reversed.value().clone(),
                tensor([0, 0], &[]),
                Value::string("BoundType"),
                bound_type,
            ],
        )
        .unwrap();
        expect_tensor(object(&upper_only), "LowerBound", [0, 0], &[]);
        expect_tensor(object(&upper_only), "UpperBound", [2, 1], &[0.75, 0.5]);
        expect_bound_types(&upper_only, &["simple", "simple"]);
    }
    let conditional = set_bounds(
        &runtime,
        &[
            expanded.value().clone(),
            Value::Num(0.25),
            Value::Num(0.5),
            Value::string("BoundType"),
            Value::string("Conditional"),
        ],
    )
    .unwrap();
    expect_bound_types(&conditional, &["conditional", "conditional"]);
    let error = block_on(frontier::estimate(&runtime, conditional.value(), None, 1))
        .expect_err("continuous frontier must not solve a conditional model");
    assert_eq!(
        error.identifier(),
        Some("RunMat:Portfolio:UnsupportedConditionalBounds"),
    );
    let copied = run(
        &runtime,
        &[
            expanded.value().clone(),
            Value::string("LowerBound"),
            tensor([1, 2], &[-0.25, 0.25]),
            Value::string("UpperBound"),
            Value::Num(0.5),
            Value::string("BoundType"),
            bound_types("Conditional"),
        ],
    )
    .unwrap();
    expect_tensor(object(&expanded), "BoundType", [0, 0], &[]);
    expect_bound_types(&copied, &["simple", "conditional"]);
    let renamed = run(
        &runtime,
        &[
            copied.value().clone(),
            Value::string("Name"),
            Value::string("mixed test"),
        ],
    )
    .unwrap();
    assert_eq!(
        expect_bound_types(&renamed, &["simple", "conditional"]),
        expect_bound_types(&copied, &["simple", "conditional"]),
    );
    let reset = set_defaults(&runtime, &[renamed.value().clone()]).unwrap();
    expect_bound_types(&reset, &["simple", "simple"]);
    expect_tensor(object(&reset), "UpperBound", [0, 0], &[]);
    assert_eq!(
        object(&reset).property("Name"),
        object(&renamed).property("Name")
    );
    expect_bound_types(&renamed, &["simple", "conditional"]);
    let cleared = set_bounds(
        &runtime,
        &[
            reversed.value().clone(),
            tensor([0, 0], &[]),
            tensor([0, 0], &[]),
        ],
    )
    .unwrap();
    assert_eq!(
        object(&cleared).property("NumAssets"),
        Some(&Value::Num(2.))
    );
    expect_tensor(object(&cleared), "LowerBound", [0, 0], &[]);
    expect_tensor(object(&cleared), "UpperBound", [0, 0], &[]);
    let still_empty = set_bounds(&runtime, &[empty.value().clone(), tensor([0, 0], &[])]).unwrap();
    expect_tensor(object(&still_empty), "NumAssets", [0, 0], &[]);
    for (args, detail) in [
        (
            vec![
                reversed.value().clone(),
                Value::Num(0.),
                tensor([0, 0], &[]),
                Value::string("NumAssets"),
                Value::Num(3.),
            ],
            "cannot change",
        ),
        (
            vec![
                reversed.value().clone(),
                tensor([1, 2], &[0.75, 0.25]),
                Value::Num(0.5),
            ],
            "partially reversed",
        ),
        (
            vec![
                reversed.value().clone(),
                Value::Num(-0.25),
                Value::Num(0.5),
                Value::string("BoundType"),
                Value::string("Conditional"),
            ],
            "nonnegative",
        ),
        (
            vec![
                empty.value().clone(),
                Value::Num(0.25),
                Value::string("NumAssets"),
                Value::Num(3.),
                Value::string("BoundType"),
                bound_types("Simple"),
            ],
            "BoundType does not match NumAssets",
        ),
        (
            vec![
                reversed.value().clone(),
                Value::Num(-0.25),
                Value::string("BoundType"),
                bound_types("Conditional"),
            ],
            "nonnegative",
        ),
    ] {
        let error = set_bounds(&runtime, &args)
            .err()
            .expect("unadmitted bounds");
        assert!(error.message().contains(detail), "{}", error.message());
    }
    let requested = set_defaults(&runtime, &[empty.value().clone(), Value::Num(3.)]).unwrap();
    assert_eq!(
        object(&requested).property("NumAssets"),
        Some(&Value::Num(3.))
    );
    expect_tensor(object(&requested), "LowerBound", [3, 1], &[0.; 3]);
    expect_bound_types(&requested, &["simple", "simple", "simple"]);
    let [lower, upper] = box_budget::get_bounds(&runtime, receiver_args(&requested), 2).unwrap();
    let lower = lower.unwrap();
    let (Value::Tensor(returned), Some(Value::Tensor(retained))) =
        (lower.value(), object(&requested).property("LowerBound"))
    else {
        panic!("getBounds returns the retained lower column");
    };
    assert_eq!(returned.shape(), [3, 1]);
    assert_eq!(
        returned.as_f64_slice().unwrap().as_ptr(),
        retained.as_f64_slice().unwrap().as_ptr()
    );
    assert_eq!(upper.unwrap().value(), &tensor([0, 0], &[]));
    let [lower, upper] = box_budget::get_budget(&runtime, receiver_args(&requested), 2).unwrap();
    assert_eq!(lower.unwrap().value(), &Value::Num(1.));
    assert_eq!(upper.unwrap().value(), &Value::Num(1.));
    assert!(set_defaults(&runtime, &[requested.value().clone(), Value::Num(2.)]).is_err());
    let lower = set_budget(&runtime, &[empty.value().clone(), Value::Num(0.5)]).unwrap();
    expect_tensor(object(&lower), "NumAssets", [0, 0], &[]);
    expect_tensor(object(&lower), "UpperBudget", [0, 0], &[]);
    assert_eq!(
        object(&lower).property("LowerBudget"),
        Some(&Value::Num(0.5))
    );
    let upper = set_budget(
        &runtime,
        &[lower.value().clone(), tensor([0, 0], &[]), Value::Num(1.)],
    )
    .unwrap();
    expect_tensor(object(&upper), "LowerBudget", [0, 0], &[]);
    assert_eq!(
        object(&upper).property("UpperBudget"),
        Some(&Value::Num(1.))
    );
    let [low, high] = box_budget::get_budget(&runtime, receiver_args(&upper), 2).unwrap();
    assert_eq!(low.unwrap().value(), &tensor([0, 0], &[]));
    assert_eq!(high.unwrap().value(), &Value::Num(1.));
    let cleared = set_budget(
        &runtime,
        &[upper.value().clone(), Value::Num(0.25), tensor([0, 0], &[])],
    )
    .unwrap();
    expect_tensor(object(&cleared), "UpperBudget", [0, 0], &[]);
    assert_eq!(
        object(&cleared).property("LowerBudget"),
        Some(&Value::Num(0.25))
    );
    let [low, high] = box_budget::get_budget(&runtime, receiver_args(&cleared), 1).unwrap();
    assert_eq!(low.unwrap().value(), &Value::Num(0.25));
    assert!(high.is_none());
    assert!(box_budget::get_bounds(&runtime, receiver_args(&cleared), 3).is_err());
    assert!(set_budget(&runtime, &[upper.value().clone(), Value::Num(0.)]).is_err());
    assert!(set_budget(
        &runtime,
        &[upper.value().clone(), Value::Num(2.), Value::Num(1.)],
    )
    .is_err());
    let original = run(
        &runtime,
        &[
            empty.value().clone(),
            Value::CharArray(CharArray::new_row("CoVaR")),
            Value::Num(0.125),
            Value::string("mean"),
            tensor([1, 2], &[0.25, 0.5]),
            Value::string("LB"),
            Value::Num(0.0),
            Value::string("budget"),
            Value::Num(1.0),
            Value::string("InitPort"),
            Value::Num(0.5),
            Value::string("Name"),
            Value::CharArray(CharArray::new_row("Test model")),
        ],
    )
    .unwrap();
    let p = object(&original);
    assert_eq!(p.property("NumAssets"), Some(&Value::Num(2.0)));
    assert_eq!(p.property("LowerBudget"), Some(&Value::Num(1.0)));
    assert_eq!(p.property("UpperBudget"), Some(&Value::Num(1.0)));
    assert_eq!(
        p.property("Name"),
        Some(&Value::CharArray(CharArray::new_row("Test model")))
    );
    expect_tensor(p, "AssetMean", [2, 1], &[0.25, 0.5]);
    expect_tensor(p, "AssetCovar", [2, 2], &[0.125, 0., 0., 0.125]);
    expect_tensor(p, "LowerBound", [2, 1], &[0., 0.]);
    expect_tensor(p, "InitPort", [2, 1], &[0.5, 0.5]);
    expect_tensor(object(&empty), "NumAssets", [0, 0], &[]);

    let revised = run(
        &runtime,
        &[
            original.value().clone(),
            Value::string("UPPERBOUND"),
            Value::Num(0.75),
            Value::string("AssetCovar"),
            tensor([2, 1], &[0.5, 0.75]),
            Value::string("InitPort"),
            tensor([0, 0], &[]),
        ],
    )
    .unwrap();
    let q = object(&revised);
    expect_tensor(q, "AssetCovar", [2, 2], &[0.5, 0., 0., 0.75]);
    expect_tensor(q, "UpperBound", [2, 1], &[0.75, 0.75]);
    expect_tensor(q, "InitPort", [0, 0], &[]);
    expect_tensor(p, "AssetCovar", [2, 2], &[0.125, 0., 0., 0.125]);
    expect_tensor(p, "UpperBound", [0, 0], &[]);
    expect_tensor(p, "InitPort", [2, 1], &[0.5, 0.5]);

    for (args, expected) in [
        (
            vec![
                original.value().clone(),
                Value::string("n"),
                Value::Num(3.0),
            ],
            "cannot change",
        ),
        (
            vec![
                original.value().clone(),
                Value::string("mean"),
                tensor([3, 1], &[0.; 3]),
            ],
            "incompatible asset dimensions",
        ),
        (
            vec![Value::string("covar"), tensor([2, 2], &[1., 2., 0., 1.])],
            "must be symmetric",
        ),
        (
            vec![Value::string("mean"), Value::Num(f64::NAN)],
            "nonfinite",
        ),
        (
            vec![
                Value::string("budget"),
                Value::Num(1.),
                Value::string("LowerBudget"),
                Value::Num(0.5),
            ],
            "duplicate",
        ),
    ] {
        let error = run(&runtime, &args)
            .err()
            .expect("invalid property must refuse");
        assert!(error.message().contains(expected), "{}", error.message());
    }
    let names = Value::StringArray(
        runmat_value::StringArray::new(vec!["ETF🧪".to_owned(), "Ω".to_owned()], vec![2, 1])
            .unwrap(),
    );
    let first = run(&runtime, &[Value::string("assetnames"), names.clone()]).unwrap();
    assert_eq!(object(&first).property("NumAssets"), Some(&Value::Num(2.)));
    assert!(runmat_builtins::standard_class_declaration(&standard::PORTFOLIO.owned()).is_none());
    assert!(!runmat_builtins::builtin_name_is_known("Portfolio"));
    {
        let _scope = runtime.enter();
        assert!(crate::class_registry::registered_constructor_identity("Portfolio").is_none());
    }
    let error = block_on(
        crate::builtins::introspection::object_serialization::prepare_mat_object_element(
            first.value().clone(),
            Some(&runtime),
        ),
    )
    .err()
    .expect("staged receiver authority must not be silently dropped by MAT save");
    assert!(error.message().contains("typed MAT serializer"));
    fn read_assets(runtime: &RuntimeContext, model: &RootedValue, expected: &[&str]) {
        let declaration = Property::AssetList.declaration();
        let path = ObjectSubscriptPath::single_in_context(
            Some(runtime),
            ObjectSubscript::member(declaration.name),
        )
        .unwrap();
        let actual = block_on(crate::object::protocol::read_subscript_path_in_context(
            runtime,
            model.value().clone(),
            path,
            None,
        ))
        .unwrap();
        let Value::Cell(cell) = actual.value() else {
            panic!("ordinary AssetList property must read as a Cell");
        };
        assert_eq!(cell.shape.as_slice(), [1, expected.len()]);
        for (actual, &expected) in cell.data().iter().zip(expected) {
            assert_eq!(actual, &Value::CharArray(CharArray::new_row(expected)));
        }
    }
    read_assets(&runtime, &first, &["ETF🧪", "Ω"]);
    let three = run(&runtime, &[Value::string("n"), Value::Num(3.)]).unwrap();
    let padded = run(
        &runtime,
        &[
            three.value().clone(),
            Value::string("assets"),
            object(&first).property("AssetList").unwrap().clone(),
        ],
    )
    .unwrap();
    read_assets(&runtime, &padded, &["ETF🧪", "Ω", "Asset3"]);
    expect_tensor(object(&three), "AssetList", [0, 0], &[]);
    let shortened = run(
        &runtime,
        &[
            Value::string("n"),
            Value::Num(1.),
            Value::string("AssetList"),
            names,
        ],
    )
    .unwrap();
    read_assets(&runtime, &shortened, &["ETF🧪"]);
    {
        let _scope = runtime.enter();
        let warnings = crate::warning_store::take_all();
        assert_eq!(warnings.len(), 2);
        assert!(warnings
            .iter()
            .all(|warning| warning.identifier == "RunMat:Portfolio:AssetListLength"));
        assert!(warnings[0].message.contains("1 too few"));
        assert!(warnings[1].message.contains("1 too many"));
    }
    assert!(run(
        &runtime,
        &[
            Value::string("AssetList"),
            Value::String(runmat_value::StringElement::Missing)
        ]
    )
    .is_err());

    let first_default = set_assets(&runtime, &[empty.value().clone()]).unwrap();
    assert_eq!(
        object(&first_default).property("NumAssets"),
        Some(&Value::Num(1.))
    );
    read_assets(&runtime, &first_default, &["Asset1"]);

    // Exercise the method's documented property controls through normal
    // value-object writes, without making the class callable in the catalog.
    fn write_control(
        runtime: &RuntimeContext,
        model: &RootedValue,
        property: Property,
        value: Value,
    ) -> RootedValue {
        assert!(property.attributes().is_hidden);
        assign_member(runtime, model.value(), property.name(), value).unwrap()
    }

    let constrained = run(
        &runtime,
        &[
            original.value().clone(),
            Value::string("ae"),
            tensor([1, 2], &[0., 1.]),
            Value::string("be"),
            Value::Num(0.2),
            Value::string("ai"),
            tensor([1, 2], &[0., -1.]),
            Value::string("bi"),
            Value::Num(0.),
        ],
    )
    .unwrap();
    // An object restored or created by name with the same stored slots is
    // not the issued receiver. It cannot opt into the hidden control writes.
    let mut plain = runmat_value::UnboundedObjectBuilder::new(standard::PORTFOLIO);
    for property in Property::ALL {
        plain.insert(
            property.name().to_owned(),
            object(&constrained)
                .property(property.name())
                .unwrap()
                .clone(),
        );
    }
    let plain = Value::Object(plain.finish());
    let control = Property::DefaultForAssetList;
    let path = ObjectSubscriptPath::single_in_context(
        Some(&runtime),
        ObjectSubscript::member(control.declaration().name),
    )
    .unwrap();
    assert!(
        block_on(crate::object::protocol::assign_subscript_path_in_context(
            &runtime,
            plain.clone(),
            path,
            vec![Value::CharArray(CharArray::new_row("Fund"))],
            None,
        ))
        .is_err()
    );
    assert!(set_assets(&runtime, std::slice::from_ref(&plain)).is_err());
    assert!(assign_member(
        &runtime,
        &plain,
        Property::Name.name(),
        Value::string("Fake")
    )
    .is_err());
    assert!(box_budget::get_budget(
        &runtime,
        FunctionArgumentView::from_slice(std::slice::from_ref(&plain)),
        2,
    )
    .is_err());
    let styled = write_control(
        &runtime,
        &constrained,
        Property::DefaultForAssetList,
        Value::CharArray(CharArray::new_row("Fund")),
    );
    let styled = write_control(
        &runtime,
        &styled,
        Property::UppercaseAssetList,
        Value::Bool(true),
    );
    let defaults = set_assets(&runtime, &[styled.value().clone()]).unwrap();
    read_assets(&runtime, &defaults, &["FUND1", "FUND2"]);

    // These labels replace the same slots in the supplied order; they do
    // not permute the moments, tracked weights, bounds or constraint columns.
    let renamed = set_assets(
        &runtime,
        &[
            defaults.value().clone(),
            Value::CharArray(CharArray::new_row("fUnD2")),
            Value::string("Fund1"),
        ],
    )
    .unwrap();
    read_assets(&runtime, &renamed, &["FUND2", "FUND1"]);
    read_assets(&runtime, &defaults, &["FUND1", "FUND2"]);
    let unchanged = set_assets(&runtime, &[renamed.value().clone()]).unwrap();
    assert_eq!(unchanged.value(), renamed.value());
    let short = set_assets(&runtime, &[renamed.value().clone(), Value::string("eTf🧪")]).unwrap();
    read_assets(&runtime, &short, &["ETF🧪", "FUND2"]);
    let clear_cell =
        Value::Cell(runmat_value::CellArray::new(vec![tensor([0, 0], &[])], 1, 1).unwrap());
    for clear in [tensor([0, 0], &[]), clear_cell] {
        let result = set_assets(&runtime, &[short.value().clone(), clear]).unwrap();
        expect_tensor(object(&result), "AssetList", [0, 0], &[]);
        let previous = object(&constrained);
        let updated = object(&result);
        assert_eq!(updated.property("NumAssets"), Some(&Value::Num(2.)));
        for key in [
            "AssetMean",
            "AssetCovar",
            "InitPort",
            "LowerBound",
            "AEquality",
            "bEquality",
            "AInequality",
            "bInequality",
        ] {
            let (Some(Value::Tensor(before)), Some(Value::Tensor(after))) =
                (previous.property(key), updated.property(key))
            else {
                panic!("retained tensor {key}");
            };
            assert_eq!(before.shape(), after.shape());
            assert_eq!(
                before.as_f64_slice().unwrap().as_ptr(),
                after.as_f64_slice().unwrap().as_ptr()
            );
        }
        assert_eq!(
            updated.property("LowerBudget"),
            previous.property("LowerBudget")
        );
    }
    let _scope = runtime.enter();
    let warnings = crate::warning_store::take_all();
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].message.contains("1 too few"));
}

struct Finite(ManagedHostEffectLedger);

impl RuntimeParallelService for Finite {
    fn supports(&self, _: ParallelCapability) -> bool {
        false
    }

    fn placement_resources(&self) -> RuntimeParallelResources {
        let snapshot = self.0.snapshot();
        RuntimeParallelResources {
            memory_available_bytes: Some(snapshot.free_bytes()),
            epoch: snapshot.epoch,
            ..Default::default()
        }
    }

    fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}

#[test]
fn portfolio_expansion_is_admitted_by_the_selected_host_and_releases_the_claim() {
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    let before = ledger.snapshot().free_bytes();
    let result = run(
        &runtime,
        &[
            Value::string("n"),
            Value::Num(2.),
            Value::string("covar"),
            Value::Num(1.),
            Value::string("ai"),
            tensor([2, 2], &[1., 0., 0., 1.]),
            Value::string("bi"),
            Value::Num(1.),
            Value::string("AssetList"),
            Value::StringArray(
                runmat_value::StringArray::new(
                    vec!["ETF🧪".to_owned(), "Ω".to_owned()],
                    vec![2, 1],
                )
                .unwrap(),
            ),
        ],
    )
    .unwrap();
    expect_tensor(object(&result), "AssetCovar", [2, 2], &[1., 0., 0., 1.]);
    expect_tensor(object(&result), "bInequality", [2, 1], &[1., 1.]);
    let Some(Value::Cell(names)) = object(&result).property("AssetList") else {
        panic!("AssetList cell");
    };
    assert!(names.data_owner().is_exact());
    for name in names.data() {
        let Value::CharArray(name) = name else {
            panic!("AssetList character row");
        };
        assert!(name.data_owner().is_exact());
    }
    assert!(ledger.snapshot().free_bytes() < before);
    let retained = ledger.snapshot().free_bytes();
    let grouped = set_groups(
        &runtime,
        &[
            result.value().clone(),
            Value::LogicalArray(
                runmat_value::LogicalArray::new(vec![1, 0, 0, 1], vec![2, 2]).unwrap(),
            ),
            Value::Num(0.),
            Value::Num(0.75),
        ],
    )
    .unwrap();
    let Some(Value::Tensor(group_matrix)) = object(&grouped).property("GroupMatrix") else {
        panic!("managed group matrix must use selected double backing");
    };
    assert!(group_matrix.shared_shape().is_admitted());
    assert!(ledger.snapshot().free_bytes() < retained);
    drop(grouped);
    assert_eq!(ledger.snapshot().free_bytes(), retained);
    let default_constraints = set_defaults(&runtime, &[result.value().clone()]).unwrap();
    let Some(Value::Tensor(lower)) = object(&default_constraints).property("LowerBound") else {
        panic!("managed lower bound");
    };
    assert_eq!(lower.as_f64_slice().unwrap(), &[0., 0.]);
    let categorical = expect_bound_types(&default_constraints, &["simple", "simple"]);
    let Some(Value::Tensor(codes)) = categorical.property("Codes") else {
        panic!("managed categorical codes");
    };
    let Some(Value::StringArray(dictionary)) = categorical.property("Categories") else {
        panic!("managed categorical dictionary");
    };
    assert!(codes.shared_shape().is_admitted());
    assert!(dictionary.data_owner().is_exact());
    assert!(dictionary
        .data()
        .iter()
        .all(|label| label.has_retained_claim()));
    assert!(ledger.snapshot().free_bytes() < retained);
    drop(default_constraints);
    assert_eq!(ledger.snapshot().free_bytes(), retained);
    let held = set_init_port(&runtime, &[result.value().clone(), Value::Num(0.25)]).unwrap();
    expect_tensor(object(&held), "InitPort", [2, 1], &[0.25; 2]);
    let Some(Value::Tensor(holdings)) = object(&held).property("InitPort") else {
        panic!("managed holdings tensor");
    };
    assert!(holdings.shared_shape().is_admitted());
    assert!(ledger.snapshot().free_bytes() < retained);
    drop(held);
    assert_eq!(ledger.snapshot().free_bytes(), retained);
    let turnover = set_turnover(
        &runtime,
        &[
            result.value().clone(),
            Value::Num(0.125),
            Value::Num(0.5),
            Value::Num(2.),
        ],
    )
    .unwrap();
    assert_eq!(
        object(&turnover).property("Turnover"),
        Some(&Value::Num(0.125))
    );
    let Some(Value::Tensor(initial)) = object(&turnover).property("InitPort") else {
        panic!("managed turnover baseline");
    };
    assert_eq!(doubles(initial), &[0.5; 2]);
    assert!(initial.shared_shape().is_admitted());
    assert!(ledger.snapshot().free_bytes() < retained);
    drop(turnover);
    assert_eq!(ledger.snapshot().free_bytes(), retained);
    let moments = set_moments(
        &runtime,
        &[
            result.value().clone(),
            Value::Num(0.25),
            tensor([1, 2], &[1., 4.]),
        ],
    )
    .unwrap();
    expect_tensor(object(&moments), "AssetMean", [2, 1], &[0.25; 2]);
    expect_tensor(object(&moments), "AssetCovar", [2, 2], &[1., 0., 0., 4.]);
    assert!(ledger.snapshot().free_bytes() < retained);
    let moment_storage = ledger.snapshot().free_bytes();
    let with_costs = set_costs(
        &runtime,
        &[
            moments.value().clone(),
            Value::Num(0.125),
            tensor([0, 0], &[]),
            Value::Num(0.),
        ],
    )
    .unwrap();
    let cost_storage = ledger.snapshot().free_bytes();
    assert!(cost_storage < moment_storage);
    let measured = measure(
        &runtime,
        &with_costs,
        &tensor([2, 1], &[0.5, 0.5]),
        evaluation::Measure::Moments,
        2,
    )
    .unwrap();
    let Value::Tensor(measured_return) = measured[1].as_ref().unwrap().value() else {
        panic!("selected net return column");
    };
    assert!(measured[0].is_some());
    assert_eq!(measured_return.as_f64_slice(), Some(&[0.125][..]));
    assert!(ledger.snapshot().free_bytes() < cost_storage);
    drop(measured);
    assert_eq!(ledger.snapshot().free_bytes(), cost_storage);
    drop(with_costs);
    assert_eq!(ledger.snapshot().free_bytes(), moment_storage);
    drop(moments);
    assert_eq!(ledger.snapshot().free_bytes(), retained);
    let denied = set_moments(
        &runtime,
        &[
            result.value().clone(),
            Value::Num(0.25),
            tensor([2, 2], &[1., 0.25, 0.25, 4.]),
        ],
    )
    .err()
    .expect("an uncertified solver workspace must not be allocated");
    assert_eq!(
        denied.identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence")
    );
    assert_eq!(ledger.snapshot().free_bytes(), retained);
    {
        // Certify a non-diagonally-dominant SPD matrix before selecting the
        // finite host. Risk must not re-enter this certificate's factor path.
        let ordinary = runtime
            .clone()
            .with_service_ports(RuntimeServicePorts::default());
        let empty = run(&ordinary, &[]).unwrap();
        let covariance = || tensor([2, 2], &[1., 2., 2., 5.]);
        let certified = set_moments(
            &ordinary,
            &[empty.value().clone(), Value::Num(0.25), covariance()],
        )
        .unwrap();
        let owner = object(&certified)
            .portfolio_covariance_certificate()
            .unwrap();
        assert_eq!(owner.unclaimed_quote().1, 1);
        let holdings = tensor([2, 1], &[0.5, 0.25]);
        let [risk, _] = measure(
            &runtime,
            &certified,
            &holdings,
            evaluation::Measure::Risk,
            1,
        )
        .expect("exact prior evidence allows bounded correlated risk");
        let risk = risk.unwrap();
        let Value::Tensor(values) = risk.value() else {
            panic!("selected risk column");
        };
        assert_eq!(values.shape(), [1, 1]);
        assert_eq!(doubles(values), &[1.0625_f64.sqrt()]);
        assert!(ledger.snapshot().free_bytes() < retained);
        drop(risk);
        assert_eq!(ledger.snapshot().free_bytes(), retained);

        // A value-semantic budget change promotes the certificate's small
        // owner, not its covariance or any temporary factor.
        let revised = set_budget(
            &runtime,
            &[certified.value().clone(), Value::Num(0.5), Value::Num(1.)],
        )
        .unwrap();
        let revised_owner = object(&revised).portfolio_covariance_certificate().unwrap();
        assert!(std::ptr::eq(
            doubles(match object(&certified).property("AssetCovar").unwrap() {
                Value::Tensor(covariance) => covariance,
                _ => unreachable!("authored covariance"),
            }),
            doubles(match object(&revised).property("AssetCovar").unwrap() {
                Value::Tensor(covariance) => covariance,
                _ => unreachable!("retained covariance"),
            }),
        ));
        assert_eq!(owner.unclaimed_quote(), (0, 0));
        assert_eq!(revised_owner.unclaimed_quote(), (0, 0));
        assert!(measure(&runtime, &revised, &holdings, evaluation::Measure::Risk, 1).is_ok());

        let before_direct = ledger.snapshot().free_bytes();
        let reassigned = assign_member(
            &runtime,
            revised.value(),
            Property::LowerBudget.name(),
            Value::Num(0.375),
        )
        .unwrap();
        assert_eq!(
            object(&reassigned).property("LowerBudget"),
            Some(&Value::Num(0.375))
        );
        assert_eq!(
            object(&revised).property("LowerBudget"),
            Some(&Value::Num(0.5))
        );
        assert!(object(&reassigned)
            .portfolio_covariance_certificate()
            .is_some());
        let replacement = object(&result).property("AssetCovar").unwrap();
        let overwritten = assign_member(
            &runtime,
            reassigned.value(),
            Property::AssetCovar.name(),
            replacement.clone(),
        )
        .unwrap();
        assert!(object(&overwritten)
            .portfolio_covariance_certificate()
            .is_none());
        assert_eq!(
            object(&overwritten).property("AssetCovar"),
            Some(replacement)
        );
        assert!(object(&reassigned)
            .portfolio_covariance_certificate()
            .is_some());
        assert!(ledger.snapshot().free_bytes() < before_direct);
        drop(overwritten);
        drop(reassigned);
        assert_eq!(ledger.snapshot().free_bytes(), before_direct);

        let old_covariance = object(&certified).property("AssetCovar").unwrap().clone();
        let reauthored = set_moments(
            &runtime,
            &[certified.value().clone(), Value::Num(0.5), old_covariance],
        )
        .expect("reauthoring the identical covariance owner does not recertify it");
        assert!(object(&reauthored)
            .portfolio_covariance_certificate()
            .is_some());
        let copied_without_proof = run(
            &ordinary,
            &[
                certified.value().clone(),
                Value::string("AssetCovar"),
                covariance(),
            ],
        )
        .unwrap();
        assert_eq!(copied_without_proof.value(), certified.value());
        assert!(object(&copied_without_proof)
            .portfolio_covariance_certificate()
            .is_none());
        let error = measure(
            &runtime,
            &copied_without_proof,
            &holdings,
            evaluation::Measure::Risk,
            1,
        )
        .err()
        .expect("an equal but separately allocated matrix cannot borrow the proof");
        assert_eq!(
            error.identifier(),
            Some("RunMat:Placement:InsufficientResourceEvidence")
        );
        let mut copied_object = object(&certified).clone();
        copied_object.replace_property_unbounded("AssetCovar".into(), covariance());
        assert!(copied_object.portfolio_covariance_certificate().is_none());
    }
    assert_eq!(ledger.snapshot().free_bytes(), retained);
    let updated = set_linear(
        &runtime,
        &[
            result.value().clone(),
            object(&result).property("AInequality").unwrap().clone(),
            Value::Num(0.75),
        ],
        linear::Kind::Inequality,
    )
    .unwrap();
    expect_tensor(object(&updated), "bInequality", [2, 1], &[0.75; 2]);
    assert!(ledger.snapshot().free_bytes() < retained);
    drop(updated);
    assert_eq!(ledger.snapshot().free_bytes(), retained);
    let extra_sparse = Value::SparseTensor(
        runmat_value::SparseTensor::new(1, 2, vec![0, 0, 1], vec![0], vec![1.]).unwrap(),
    );
    let stacked = add_linear(
        &runtime,
        &[result.value().clone(), extra_sparse, Value::Num(0.375)],
        linear::Kind::Inequality,
    )
    .unwrap();
    let Some(Value::SparseTensor(matrix)) = object(&stacked).property("AInequality") else {
        panic!("a sparse appended block must keep the result sparse");
    };
    assert_eq!((matrix.rows, matrix.cols), (3, 2));
    assert_eq!(matrix.as_f64_slice(), Some(&[1., 1., 1.][..]));
    assert_eq!(&matrix.col_ptrs[..], &[0, 1, 3]);
    assert_eq!(&matrix.row_indices[..], &[0, 1, 2]);
    expect_tensor(object(&stacked), "bInequality", [3, 1], &[1., 1., 0.375]);
    assert!(ledger.snapshot().free_bytes() < retained);
    drop(stacked);
    assert_eq!(ledger.snapshot().free_bytes(), retained);
    let renamed = set_assets(
        &runtime,
        &[
            result.value().clone(),
            Value::string("X"),
            Value::string("Y"),
        ],
    )
    .unwrap();
    assert!(ledger.snapshot().free_bytes() < retained);
    let Some(Value::Cell(names)) = object(&renamed).property("AssetList") else {
        panic!("AssetList cell");
    };
    assert!(names.data_owner().is_exact());
    drop(renamed);
    assert_eq!(ledger.snapshot().free_bytes(), retained);
    let denied = block_on(frontier::estimate(&runtime, result.value(), None, 1))
        .err()
        .expect("solver workspace cannot be assumed finite");
    assert_eq!(
        denied.identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence"),
    );
    let denied = block_on(frontier::estimate_by_return(
        &runtime,
        result.value(),
        &Value::Num(0.125),
        1,
    ))
    .err()
    .expect("target-return solver workspace cannot be assumed finite");
    assert_eq!(
        denied.identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence"),
    );
    let denied = block_on(frontier::estimate_frontier(
        &runtime,
        result.value(),
        None,
        1,
    ))
    .err()
    .expect("even the default frontier grid needs the admitted solver workspace");
    assert_eq!(
        denied.identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence"),
    );
    assert_eq!(ledger.snapshot().free_bytes(), retained);
    drop(result);
    assert_eq!(ledger.snapshot().free_bytes(), before);
    let error = run(
        &runtime,
        &[
            Value::string("n"),
            Value::Num(10_000.),
            Value::string("covar"),
            Value::Num(1.),
        ],
    )
    .err()
    .expect("large covariance cannot be expanded under this selected budget");
    assert_eq!(error.identifier(), Some("RunMat:Portfolio:Allocation"));
    assert_eq!(ledger.snapshot().free_bytes(), before);
    let empty = run(&runtime, &[]).unwrap();
    let retained = ledger.snapshot().free_bytes();
    let error = set_defaults(&runtime, &[empty.value().clone(), Value::Num(1_000_000.)])
        .err()
        .expect("lower weight vector must be admitted before allocation");
    assert_eq!(error.identifier(), Some("RunMat:Portfolio:Allocation"));
    assert_eq!(ledger.snapshot().free_bytes(), retained);
    let error = set_bounds(
        &runtime,
        &[
            empty.value().clone(),
            Value::Num(0.),
            Value::Num(1.),
            Value::string("NumAssets"),
            Value::Num(1_000_000.),
        ],
    )
    .err()
    .expect("scalar bounds must be admitted before expansion");
    assert_eq!(error.identifier(), Some("RunMat:Portfolio:Allocation"));
    assert_eq!(ledger.snapshot().free_bytes(), retained);
    drop(empty);
    assert_eq!(ledger.snapshot().free_bytes(), before);
    let error = run(
        &runtime,
        &[
            Value::string("n"),
            Value::Num(1_000_000.),
            Value::string("AssetList"),
            Value::string("Only1"),
        ],
    )
    .err()
    .expect("cell slots must be admitted before producing default labels");
    assert_eq!(error.identifier(), Some("RunMat:Portfolio:Allocation"));
    assert_eq!(ledger.snapshot().free_bytes(), before);
    {
        let _scope = runtime.enter();
        assert!(crate::warning_store::take_all().is_empty());
    }

    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let runtime = runtime.with_cancellation_token(cancellation.token());
    runtime.set_error_namespace("PortfolioFixture");
    cancellation.cancel(runmat_execution::CancellationReason::User);
    let error = run(&runtime, &[])
        .err()
        .expect("cancelled work cannot publish");
    assert_eq!(error.identifier(), Some("PortfolioFixture:Cancelled"));
    assert_eq!(ledger.snapshot().free_bytes(), before);
}

#[test]
fn frontier_limits_solve_exact_budgets_cash_and_original_certificates() {
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let constraints = run(
        &runtime,
        &[
            Value::string("NumAssets"),
            Value::Num(2.),
            Value::string("lb"),
            Value::Num(0.0),
            Value::string("budget"),
            Value::Num(1.0),
            Value::string("InitPort"),
            Value::Num(0.5),
        ],
    )
    .unwrap();
    let original = set_moments(
        &runtime,
        &[
            constraints.value().clone(),
            tensor([1, 2], &[0.125, 0.25]),
            tensor([2, 1], &[1.0, 4.0]),
        ],
    )
    .unwrap();
    // Assign the documented fields one at a time, as regular stored values.
    // Later edits neither normalize the old generation nor rewrite its data.
    let empty = run(&runtime, &[]).unwrap();
    let mut direct = run(&runtime, &[]).unwrap();
    for property in [
        Property::NumAssets,
        Property::AssetMean,
        Property::AssetCovar,
        Property::LowerBudget,
        Property::UpperBudget,
        Property::LowerBound,
        Property::InitPort,
    ] {
        direct = assign_member(
            &runtime,
            direct.value(),
            property.name(),
            object(&original).property(property.name()).unwrap().clone(),
        )
        .unwrap();
    }
    assert_eq!(direct.value(), original.value());
    expect_tensor(object(&empty), "NumAssets", [0, 0], &[]);
    assert!(assign_member(&runtime, direct.value(), "lb", Value::Num(0.)).is_err());
    let unvalidated =
        assign_member(&runtime, direct.value(), "AssetMean", Value::Num(0.5)).unwrap();
    let path = ObjectSubscriptPath::single_in_context(
        Some(&runtime),
        ObjectSubscript::member(Property::AssetMean.declaration().name),
    )
    .unwrap();
    let authored = block_on(crate::object::protocol::read_subscript_path_in_context(
        &runtime,
        unvalidated.value().clone(),
        path,
        None,
    ))
    .unwrap();
    assert_eq!(authored.value(), &Value::Num(0.5));
    assert!(block_on(frontier::estimate(&runtime, unvalidated.value(), None, 1)).is_err());
    let normalized = run(
        &runtime,
        &[
            unvalidated.value().clone(),
            Value::string("AssetMean"),
            Value::Num(0.5),
        ],
    )
    .unwrap();
    expect_tensor(object(&normalized), "AssetMean", [2, 1], &[0.5; 2]);
    fn check(result: Option<RootedValue>, shape: [usize; 2], expected: &[f64]) {
        let result = result.expect("requested output");
        let Value::Tensor(tensor) = result.value() else {
            panic!("portfolio column");
        };
        assert_eq!(tensor.shape(), shape);
        assert_eq!(tensor.len(), expected.len());
        for (actual, expected) in tensor.as_f64_slice().unwrap().iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
        }
    }
    let defaulted_turnover =
        run(&runtime, &[Value::string("Turnover"), Value::Num(0.125)]).unwrap();
    assert_eq!(
        object(&defaulted_turnover).property("NumAssets"),
        Some(&Value::Num(1.))
    );
    expect_tensor(object(&defaulted_turnover), "InitPort", [1, 1], &[0.]);
    {
        let _scope = runtime.enter();
        let warnings = crate::warning_store::take_all();
        assert_eq!(warnings.len(), 1);
        assert_eq!(
            warnings[0].identifier,
            "RunMat:Portfolio:DefaultInitialHoldings"
        );
    }
    for invalid in [
        Value::Num(-0.125),
        Value::Num(f64::INFINITY),
        tensor([1, 2], &[0., 1.]),
    ] {
        assert!(set_turnover(&runtime, &[original.value().clone(), invalid]).is_err());
    }
    let turnover = set_turnover(&runtime, &[original.value().clone(), Value::Num(0.125)]).unwrap();
    assert_eq!(
        object(&turnover).property("Turnover"),
        Some(&Value::Num(0.125))
    );
    expect_tensor(object(&turnover), "InitPort", [2, 1], &[0.5; 2]);
    let rebuilt = run(
        &runtime,
        &[
            original.value().clone(),
            Value::string("Turnover"),
            Value::Num(0.125),
        ],
    )
    .unwrap();
    assert_eq!(turnover.value(), rebuilt.value());
    let dotted = assign_member(&runtime, original.value(), "Turnover", Value::Num(0.125)).unwrap();
    assert_eq!(turnover.value(), dotted.value());
    let cleared = set_turnover(&runtime, &[turnover.value().clone(), tensor([0, 0], &[])]).unwrap();
    assert_eq!(cleared.value(), original.value());
    let [weights, buys, sells] =
        block_on(frontier::estimate(&runtime, turnover.value(), None, 3)).unwrap();
    check(weights, [2, 2], &[0.625, 0.375, 0.375, 0.625]);
    check(buys, [2, 2], &[0.125, 0., 0., 0.125]);
    check(sells, [2, 2], &[0., 0.125, 0.125, 0.]);
    // Cost-free gross-return target QP still enforces the same turnover row.
    let [weights, _, _] = block_on(frontier::estimate_by_return(
        &runtime,
        turnover.value(),
        &Value::Num(0.1875),
        1,
    ))
    .unwrap();
    check(weights, [2, 1], &[0.5, 0.5]);
    let paid = set_costs(
        &runtime,
        &[
            turnover.value().clone(),
            Value::Num(0.03125),
            Value::Num(0.03125),
        ],
    )
    .unwrap();
    let [weights, _, _] = block_on(frontier::estimate(
        &runtime,
        paid.value(),
        Some(&Value::string("Max")),
        1,
    ))
    .unwrap();
    check(weights, [2, 1], &[0.375, 0.625]);
    let constraint = turnover::Constraint {
        initial: &[0.5, 0.5],
        maximum: 0.125,
    };
    let mut work = Work::capture_for(&runtime, "estimateFrontierLimits").unwrap();
    let mut rounded_out = [0.625_f64.next_up(), 0.375];
    assert!(!block_on(constraint.contains(&rounded_out, &mut work.cooperation)).unwrap());
    assert!(block_on(constraint.project(&mut rounded_out, &mut work.cooperation)).unwrap());
    let [mean, covariance] = moments::get(&runtime, receiver_args(&original), 2).unwrap();
    check(mean, [2, 1], &[0.125, 0.25]);
    check(covariance, [2, 2], &[1., 0., 0., 4.]);
    let [mean, covariance] = moments::get(&runtime, receiver_args(&original), 1).unwrap();
    check(mean, [2, 1], &[0.125, 0.25]);
    assert!(covariance.is_none());
    let correlated = set_moments(
        &runtime,
        &[
            original.value().clone(),
            Value::Num(0.125),
            tensor([2, 2], &[1., 0.25, 0.25, 4.]),
        ],
    )
    .unwrap();
    let [mean, covariance] = moments::get(&runtime, receiver_args(&correlated), 2).unwrap();
    check(mean, [2, 1], &[0.125; 2]);
    check(covariance, [2, 2], &[1., 0.25, 0.25, 4.]);
    let [risk, rest] = measure(
        &runtime,
        &correlated,
        &tensor([2, 1], &[0.5, 0.25]),
        evaluation::Measure::Risk,
        1,
    )
    .unwrap();
    check(risk, [1, 1], &[0.75]);
    assert!(rest.is_none());
    let retained = set_moments(&runtime, &[correlated.value().clone(), Value::Num(0.25)]).unwrap();
    let field = |model: &RootedValue| {
        let Some(Value::Tensor(covariance)) = object(model).property("AssetCovar") else {
            panic!("retained covariance");
        };
        covariance.as_f64_slice().unwrap().as_ptr()
    };
    assert_eq!(field(&retained), field(&correlated));
    let cleared = set_moments(
        &runtime,
        &[
            retained.value().clone(),
            Value::Num(0.25),
            tensor([0, 0], &[]),
        ],
    )
    .unwrap();
    expect_tensor(object(&cleared), "AssetCovar", [0, 0], &[]);
    expect_tensor(
        object(&retained),
        "AssetCovar",
        [2, 2],
        &[1., 0.25, 0.25, 4.],
    );
    let [expected, rest] = measure(
        &runtime,
        &cleared,
        &tensor([2, 1], &[0.5, 0.25]),
        evaluation::Measure::Return,
        1,
    )
    .unwrap();
    check(expected, [1, 1], &[0.1875]);
    assert!(rest.is_none());
    let nonconvex = set_moments(
        &runtime,
        &[
            original.value().clone(),
            Value::Num(0.125),
            tensor([2, 2], &[1., 2., 2., 1.]),
        ],
    )
    .err()
    .expect("symmetric but indefinite covariance must fail the same certificate as frontiers");
    assert_eq!(nonconvex.identifier(), Some("RunMat:Portfolio:Nonconvex"));
    for malformed in [tensor([2, 2], &[1., 0., 1., 4.]), tensor([3, 1], &[1.0; 3])] {
        assert!(set_moments(
            &runtime,
            &[original.value().clone(), Value::Num(0.125), malformed],
        )
        .is_err());
    }
    // Explicit Both, omitted Choice and [] all select min risk first.
    for (case, choice) in [None, Some(Value::string("Both")), Some(tensor([0, 0], &[]))]
        .into_iter()
        .enumerate()
    {
        let source = if case == 0 {
            direct.value()
        } else {
            original.value()
        };
        let [weights, purchases, sales] =
            block_on(frontier::estimate(&runtime, source, choice.as_ref(), 3)).unwrap();
        if case == 0 {
            let [risk, ret] = measure(
                &runtime,
                &original,
                weights.as_ref().unwrap().value(),
                evaluation::Measure::Moments,
                2,
            )
            .unwrap();
            check(risk, [2, 1], &[0.8_f64.sqrt(), 2.]);
            check(ret, [2, 1], &[0.15, 0.25]);
        }
        check(weights, [2, 2], &[0.8, 0.2, 0.0, 1.0]);
        check(purchases, [2, 2], &[0.3, 0.0, 0.0, 0.5]);
        check(sales, [2, 2], &[0.0, 0.3, 0.5, 0.0]);
    }
    let constrained_groups = set_groups(
        &runtime,
        &[
            original.value().clone(),
            tensor([1, 2], &[1., 0.]),
            Value::Num(0.375),
            Value::Num(0.625),
        ],
    )
    .unwrap();
    let [weights, _, _] = block_on(frontier::estimate(
        &runtime,
        constrained_groups.value(),
        None,
        1,
    ))
    .unwrap();
    // The upper group bound binds the minimum-variance QP. The lower bound
    // binds the maximum-return LP on the same authored object.
    check(weights, [2, 2], &[0.625, 0.375, 0.375, 0.625]);
    let cash_proxy = run(
        &runtime,
        &[
            original.value().clone(),
            Value::string("RiskFreeRate"),
            Value::Num(0.0625),
        ],
    )
    .unwrap();
    // Zero and short/leveraged supplied holdings are measured as supplied,
    // even though this model's ordinary frontier fixes its risky sum at one.
    let explicit = tensor([2, 3], &[0.5, 0.25, 0., 0., 1.25, -0.25]);
    let [risk, ret] = measure(
        &runtime,
        &cash_proxy,
        &explicit,
        evaluation::Measure::Moments,
        2,
    )
    .unwrap();
    check(risk, [3, 1], &[0.5_f64.sqrt(), 0., 1.8125_f64.sqrt()]);
    check(ret, [3, 1], &[0.140625, 0.0625, 0.09375]);

    let net = set_costs(
        &runtime,
        &[
            cash_proxy.value().clone(),
            tensor([1, 2], &[0.015625, -0.03125]),
            tensor([2, 1], &[0.015625, 0.125]),
            tensor([1, 2], &[0.5, 0.25]),
            Value::Num(2.),
        ],
    )
    .unwrap();
    let [buy, sell] = costs::get(&runtime, receiver_args(&net), 2).unwrap();
    check(buy, [2, 1], &[0.015625, -0.03125]);
    check(sell, [2, 1], &[0.015625, 0.125]);
    let rebalanced = tensor([2, 3], &[0.5, 0.25, 0.75, 0.125, 0.25, 0.5]);
    let [risk, ret] =
        measure(&runtime, &net, &rebalanced, evaluation::Measure::Moments, 2).unwrap();
    // First column does not trade. The third earns a net credit from the
    // negative second-asset buy rate. Risk is independent of these costs.
    check(
        risk,
        [3, 1],
        &[0.5_f64.sqrt(), 0.625_f64.sqrt(), 1.0625_f64.sqrt()],
    );
    check(ret, [3, 1], &[0.140625, 0.11328125, 0.17578125]);
    assert!(set_init_port(&runtime, &[net.value().clone(), tensor([0, 0], &[])]).is_err());
    let revised_holdings = set_init_port(
        &runtime,
        &[net.value().clone(), tensor([1, 2], &[0.75, 0.125])],
    )
    .unwrap();
    assert_eq!(field(&revised_holdings), field(&net));
    expect_tensor(object(&net), "InitPort", [2, 1], &[0.5, 0.25]);
    let [risk, ret] = measure(
        &runtime,
        &revised_holdings,
        &rebalanced,
        evaluation::Measure::Moments,
        2,
    )
    .unwrap();
    check(
        risk,
        [3, 1],
        &[0.5_f64.sqrt(), 0.625_f64.sqrt(), 1.0625_f64.sqrt()],
    );
    check(ret, [3, 1], &[0.140625, 0.1328125, 0.17578125]);
    // Gross return would choose the second asset alone. These signed
    // rates instead favor the smallest allowed holding in that asset;
    // the first asset's buy credit must not fund a round trip.
    let constrained = set_linear(
        &runtime,
        &[
            cash_proxy.value().clone(),
            tensor([1, 2], &[1., 0.]),
            Value::Num(0.84375),
        ],
        linear::Kind::Inequality,
    )
    .unwrap();
    let net_max = set_costs(
        &runtime,
        &[
            constrained.value().clone(),
            tensor([2, 1], &[-0.015625, 0.1875]),
            tensor([2, 1], &[0.03125, 0.125]),
            tensor([2, 1], &[0.75, 0.125]),
        ],
    )
    .unwrap();
    let max_only = Value::string("Max");
    let [weights, purchases, sales] = block_on(frontier::estimate(
        &runtime,
        net_max.value(),
        Some(&max_only),
        3,
    ))
    .unwrap();
    let [ret, _] = measure(
        &runtime,
        &net_max,
        weights.as_ref().unwrap().value(),
        evaluation::Measure::Return,
        1,
    )
    .unwrap();
    check(weights, [2, 1], &[0.84375, 0.15625]);
    check(purchases, [2, 1], &[0.09375, 0.03125]);
    check(sales, [2, 1], &[0., 0.]);
    check(ret, [1, 1], &[0.14013671875]);
    let [limits, _, _] = block_on(frontier::estimate(&runtime, net_max.value(), None, 1)).unwrap();
    check(limits, [2, 2], &[0.8, 0.2, 0.84375, 0.15625]);
    // Include the near-tangent return at which canonicalizing the trades
    // changes the original KKT stationarity despite a tight feasible point.
    let near_tangent = 0.1367454527261998;
    let near_first = (near_tangent - 0.07421875) / 0.078125;
    let near_second = 1. - near_first;
    let targets = tensor([4, 1], &[0.138427734375, 0.1, 0.2, near_tangent]);
    let [weights, purchases, sales] = block_on(frontier::estimate_by_return(
        &runtime,
        net_max.value(),
        &targets,
        3,
    ))
    .unwrap();
    let [net_returns, _] = measure(
        &runtime,
        &net_max,
        weights.as_ref().unwrap().value(),
        evaluation::Measure::Return,
        1,
    )
    .unwrap();
    check(
        weights,
        [2, 4],
        &[
            0.821875,
            0.178125,
            0.8,
            0.2,
            0.84375,
            0.15625,
            near_first,
            near_second,
        ],
    );
    check(
        purchases,
        [2, 4],
        &[
            0.071875,
            0.053125,
            0.05,
            0.075,
            0.09375,
            0.03125,
            near_first - 0.75,
            near_second - 0.125,
        ],
    );
    check(sales, [2, 4], &[0.; 8]);
    check(
        net_returns,
        [4, 1],
        &[0.138427734375, 0.13671875, 0.14013671875, near_tangent],
    );
    {
        let _scope = runtime.enter();
        let warnings = crate::warning_store::take_all();
        assert_eq!(warnings.len(), 1);
        assert_eq!(
            warnings[0].identifier,
            "RunMat:Portfolio:TargetReturnOutOfRange"
        );
    }
    let [grid, _, _] = block_on(frontier::estimate_frontier(
        &runtime,
        net_max.value(),
        Some(&Value::Num(3.)),
        1,
    ))
    .unwrap();
    check(
        grid,
        [2, 3],
        &[0.8, 0.2, 0.821875, 0.178125, 0.84375, 0.15625],
    );
    // A below-only target must return the certified minimum itself. It
    // must report the clamp even without an above-range request in the call.
    let [minimum, _, _] = block_on(frontier::estimate(
        &runtime,
        net_max.value(),
        Some(&Value::string("Min")),
        1,
    ))
    .unwrap();
    let below = [
        net_max.value().clone(),
        Value::Num(0.5),
        Value::string("Method"),
        Value::string("iterative"),
    ];
    let [clamped, _, _] = block_on(frontier::estimate_by_risk(
        &runtime,
        FunctionArgumentView::from_slice(&below),
        1,
    ))
    .unwrap();
    let (Value::Tensor(minimum), Value::Tensor(clamped)) = (
        minimum.as_ref().unwrap().value(),
        clamped.as_ref().unwrap().value(),
    ) else {
        panic!("expected certified minimum and below-range holdings");
    };
    assert_eq!(clamped.shape(), minimum.shape());
    assert!(clamped
        .as_f64_slice()
        .unwrap()
        .iter()
        .zip(minimum.as_f64_slice().unwrap())
        .all(|(actual, selected)| actual.to_bits() == selected.to_bits()));
    {
        let _scope = runtime.enter();
        let warnings = crate::warning_store::take_all();
        assert_eq!(warnings.len(), 1);
        assert_eq!(
            warnings[0].identifier,
            "RunMat:Portfolio:TargetRiskOutOfRange"
        );
    }
    let target_risk = 0.803125_f64.sqrt();
    let risk_args = [
        net_max.value().clone(),
        tensor([1, 3], &[target_risk, 0.5, 2.]),
        Value::string("Method"),
        Value::string("iterative"),
    ];
    let [weights, purchases, sales] = block_on(frontier::estimate_by_risk(
        &runtime,
        FunctionArgumentView::from_slice(&risk_args),
        3,
    ))
    .unwrap();
    let [risks, net_returns] = measure(
        &runtime,
        &net_max,
        weights.as_ref().unwrap().value(),
        evaluation::Measure::Moments,
        2,
    )
    .unwrap();
    let Value::Tensor(observed_risks) = risks.as_ref().unwrap().value() else {
        panic!("portfolio risk readback");
    };
    let observed = observed_risks.as_f64_slice().unwrap()[0];
    assert!(observed <= target_risk);
    assert!(target_risk - observed <= 1e-8);
    check(
        risks,
        [3, 1],
        &[target_risk, 0.8_f64.sqrt(), 0.8095703125_f64.sqrt()],
    );
    check(
        net_returns,
        [3, 1],
        &[0.138671875, 0.13671875, 0.14013671875],
    );
    check(weights, [2, 3], &[0.825, 0.175, 0.8, 0.2, 0.84375, 0.15625]);
    check(
        purchases,
        [2, 3],
        &[0.075, 0.05, 0.05, 0.075, 0.09375, 0.03125],
    );
    check(sales, [2, 3], &[0.; 6]);
    {
        let _scope = runtime.enter();
        let warnings = crate::warning_store::take_all();
        assert_eq!(warnings.len(), 1);
        assert_eq!(
            warnings[0].identifier,
            "RunMat:Portfolio:TargetRiskOutOfRange"
        );
    }
    let [weights, purchases, sales] = block_on(frontier::estimate_by_risk(
        &runtime,
        FunctionArgumentView::from_slice(&risk_args[..2]),
        3,
    ))
    .unwrap();
    let [risks, returns] = measure(
        &runtime,
        &net_max,
        weights.as_ref().unwrap().value(),
        evaluation::Measure::Moments,
        2,
    )
    .unwrap();
    let Value::Tensor(direct_risks) = risks.as_ref().unwrap().value() else {
        panic!("direct risk readback")
    };
    assert!(direct_risks.as_f64_slice().unwrap()[0] <= target_risk);
    check(
        risks,
        [3, 1],
        &[target_risk, 0.8_f64.sqrt(), 0.8095703125_f64.sqrt()],
    );
    check(returns, [3, 1], &[0.138671875, 0.13671875, 0.14013671875]);
    check(weights, [2, 3], &[0.825, 0.175, 0.8, 0.2, 0.84375, 0.15625]);
    check(
        purchases,
        [2, 3],
        &[0.075, 0.05, 0.05, 0.075, 0.09375, 0.03125],
    );
    check(sales, [2, 3], &[0.; 6]);
    {
        let _scope = runtime.enter();
        let warnings = crate::warning_store::take_all();
        assert_eq!(warnings.len(), 1);
        assert_eq!(
            warnings[0].identifier,
            "RunMat:Portfolio:TargetRiskOutOfRange"
        );
    }
    let singular = set_moments(
        &runtime,
        &[
            original.value().clone(),
            tensor([2, 1], &[0.125, 0.25]),
            tensor([2, 2], &[1., -1., -1., 1.]),
        ],
    )
    .unwrap();
    let direct_args = [
        singular.value().clone(),
        tensor([2, 1], &[0.5, 0.]),
        Value::string("Method"),
        Value::string("direct"),
    ];
    let [weights, _, _] = block_on(frontier::estimate_by_risk(
        &runtime,
        FunctionArgumentView::from_slice(&direct_args),
        1,
    ))
    .unwrap();
    let [risks, _] = measure(
        &runtime,
        &singular,
        weights.as_ref().unwrap().value(),
        evaluation::Measure::Risk,
        1,
    )
    .unwrap();
    let Value::Tensor(risks) = risks.as_ref().unwrap().value() else {
        panic!("singular risk readback")
    };
    assert_eq!(risks.as_f64_slice().unwrap()[1], 0.);
    check(weights, [2, 2], &[0.25, 0.75, 0.5, 0.5]);

    let constrained_risk =
        set_turnover(&runtime, &[singular.value().clone(), Value::Num(0.125)]).unwrap();
    let constrained_args = [constrained_risk.value().clone(), Value::Num(0.125)];
    let [weights, _, _] = block_on(frontier::estimate_by_risk(
        &runtime,
        FunctionArgumentView::from_slice(&constrained_args),
        1,
    ))
    .unwrap();
    check(weights, [2, 1], &[0.4375, 0.5625]);

    // An interior exact binary64 result exists despite a coupled equality
    // and neither asset having an authored upper bound.
    let coupled = run(
        &runtime,
        &[
            Value::string("AssetMean"),
            tensor([2, 1], &[1., 0.]),
            Value::string("AssetCovar"),
            tensor([2, 1], &[1., 0.]),
            Value::string("lb"),
            Value::Num(0.),
            Value::string("ae"),
            tensor([1, 2], &[1., 2.]),
            Value::string("be"),
            Value::Num(1.),
        ],
    )
    .unwrap();
    let coupled_args = [coupled.value().clone(), tensor([1, 3], &[0.5, 1., 1.25])];
    let [weights, _, _] = block_on(frontier::estimate_by_risk(
        &runtime,
        FunctionArgumentView::from_slice(&coupled_args),
        1,
    ))
    .unwrap();
    let Value::Tensor(coupled_weights) = weights.as_ref().unwrap().value() else {
        panic!("coupled weights")
    };
    let w = coupled_weights.as_f64_slice().unwrap();
    let exact = |number| num_rational::BigRational::from_float(number).unwrap();
    for pair in w.chunks_exact(2) {
        assert_eq!(exact(pair[0]) + exact(2.) * exact(pair[1]), exact(1.));
    }
    assert!(w[0] <= 0.5);
    check(weights, [2, 3], &[0.5, 0.25, 1., 0., 1., 0.]);
    {
        let _scope = runtime.enter();
        let warnings = crate::warning_store::take_all();
        assert_eq!(warnings.len(), 1);
        assert_eq!(
            warnings[0].identifier,
            "RunMat:Portfolio:TargetRiskOutOfRange"
        );
    }

    // Feed the two actual measured endpoint risks back into the direct
    // call. The upper risk rounds up, so the exact inequality is strict
    // even though the caller specified the reported endpoint itself.
    let endpoint_model = set_moments(
        &runtime,
        &[
            original.value().clone(),
            tensor([2, 1], &[0.125, 0.25]),
            tensor([2, 1], &[0., 2.]),
        ],
    )
    .unwrap();
    // With nonnegative unit-budget holdings and this diagonal covariance,
    // all-in first and all-in second are the exact minimum and maximum.
    let endpoint_weights = tensor([2, 2], &[1., 0., 0., 1.]);
    let [reported, _] = measure(
        &runtime,
        &endpoint_model,
        &endpoint_weights,
        evaluation::Measure::Risk,
        1,
    )
    .unwrap();
    let reported = reported.as_ref().unwrap().value();
    let Value::Tensor(reported_risks) = reported else {
        panic!("expected reported endpoint risks");
    };
    let [reported_min, reported_max] = reported_risks.as_f64_slice().unwrap() else {
        panic!("expected the two reported endpoint risks");
    };
    assert_eq!(*reported_min, 0.);
    let reported_cap = exact(*reported_max);
    assert!(&reported_cap * &reported_cap > exact(2.));
    let reported_args = [endpoint_model.value().clone(), reported.clone()];
    let [round_trip, _, _] = block_on(frontier::estimate_by_risk(
        &runtime,
        FunctionArgumentView::from_slice(&reported_args),
        1,
    ))
    .unwrap();
    check(round_trip, [2, 2], &[1., 0., 0., 1.]);
    {
        let _scope = runtime.enter();
        assert!(crate::warning_store::take_all().is_empty());
    }

    // The only feasible portfolio reports risk 1 in binary64, but its
    // original variance is strictly greater than 1. Returning the point
    // is allowed only as an explicitly diagnosed below-range clamp.
    let rounded_endpoint = run(
        &runtime,
        &[
            Value::string("AssetMean"),
            tensor([2, 1], &[1., 0.]),
            Value::string("AssetCovar"),
            tensor([2, 1], &[1., 2_f64.powi(-54)]),
            Value::string("lb"),
            Value::Num(1.),
            Value::string("ub"),
            Value::Num(1.),
        ],
    )
    .unwrap();
    let rounded_args = [rounded_endpoint.value().clone(), Value::Num(1.)];
    let [weights, _, _] = block_on(frontier::estimate_by_risk(
        &runtime,
        FunctionArgumentView::from_slice(&rounded_args),
        1,
    ))
    .unwrap();
    check(weights, [2, 1], &[1., 1.]);
    {
        let _scope = runtime.enter();
        let warnings = crate::warning_store::take_all();
        assert_eq!(warnings.len(), 1);
        assert_eq!(
            warnings[0].identifier,
            "RunMat:Portfolio:TargetRiskOutOfRange"
        );
    }

    // The rational optimizer may certify 1/3, but no binary64 publication
    // can satisfy the original 3*w=1 row exactly.
    let nondyadic = run(
        &runtime,
        &[
            Value::string("AssetMean"),
            Value::Num(1.),
            Value::string("AssetCovar"),
            Value::Num(1.),
            Value::string("lb"),
            Value::Num(0.),
            Value::string("ub"),
            Value::Num(1.),
            Value::string("ae"),
            Value::Num(3.),
            Value::string("be"),
            Value::Num(1.),
        ],
    )
    .unwrap();
    let nondyadic_args = [nondyadic.value().clone(), Value::Num(0.5)];
    let rejected = block_on(frontier::estimate_by_risk(
        &runtime,
        FunctionArgumentView::from_slice(&nondyadic_args),
        1,
    ))
    .err()
    .expect("a rounded holding cannot impersonate an exact constrained point");
    assert_eq!(rejected.identifier(), Some("RunMat:Portfolio:Unverified"));
    // Zero covariance leaves the entire feasible segment at minimum risk.
    // Exact net targets lie on opposite sides of the initial-holdings knot.
    let flat_risk = set_moments(
        &runtime,
        &[
            original.value().clone(),
            tensor([2, 1], &[0.125, 0.25]),
            Value::Num(0.),
        ],
    )
    .unwrap();
    let flat_risk = set_costs(
        &runtime,
        &[
            flat_risk.value().clone(),
            tensor([2, 1], &[0.015625, 0.0625]),
            tensor([2, 1], &[0.03125, 0.015625]),
            tensor([2, 1], &[0.125, 0.875]),
        ],
    )
    .unwrap();
    let [weights, buys, sells] = block_on(frontier::estimate_by_return(
        &runtime,
        flat_risk.value(),
        &tensor([1, 2], &[0.19140625, 0.236328125]),
        3,
    ))
    .unwrap();
    let [risk, net_returns] = measure(
        &runtime,
        &flat_risk,
        weights.as_ref().unwrap().value(),
        evaluation::Measure::Moments,
        2,
    )
    .unwrap();
    check(weights, [2, 2], &[0.4, 0.6, 0.0625, 0.9375]);
    check(buys, [2, 2], &[0.275, 0., 0., 0.0625]);
    check(sells, [2, 2], &[0., 0.275, 0.0625, 0.]);
    check(risk, [2, 1], &[0., 0.]);
    check(net_returns, [2, 1], &[0.19140625, 0.236328125]);
    let flat_targets = [
        flat_risk.value().clone(),
        tensor([2, 1], &[0., 0.1]),
        Value::string("Method"),
        Value::string("iterative"),
    ];
    let [flat_weights, no_buys, no_sells] = block_on(frontier::estimate_by_risk(
        &runtime,
        FunctionArgumentView::from_slice(&flat_targets),
        1,
    ))
    .unwrap();
    // The strictly higher-return point on the same zero-risk face
    // dominates the arbitrary minimum-risk solution for both targets.
    check(flat_weights, [2, 2], &[0., 1., 0., 1.]);
    assert!(no_buys.is_none() && no_sells.is_none());
    let round_trip_credit = set_costs(
        &runtime,
        &[net_max.value().clone(), tensor([2, 1], &[-0.25, 0.1875])],
    )
    .unwrap();
    let unsupported = block_on(frontier::estimate(
        &runtime,
        round_trip_credit.value(),
        Some(&max_only),
        1,
    ))
    .err()
    .expect("nonconvex rates must not use the split-trade LP");
    assert_eq!(
        unsupported.identifier(),
        Some("RunMat:Portfolio:UnsupportedTransactionCosts")
    );
    let [pure_risk, _, _] = block_on(frontier::estimate(
        &runtime,
        round_trip_credit.value(),
        Some(&Value::string("Min")),
        1,
    ))
    .unwrap();
    check(pure_risk, [2, 1], &[0.8, 0.2]);
    let empty = tensor([0, 0], &[]);
    assert!(set_costs(
        &runtime,
        &[
            net.value().clone(),
            Value::Num(0.1),
            empty.clone(),
            empty.clone()
        ],
    )
    .is_err());
    let sales_only = set_costs(&runtime, &[net.value().clone(), empty.clone()]).unwrap();
    expect_tensor(object(&sales_only), "BuyCost", [0, 0], &[]);
    expect_tensor(object(&sales_only), "SellCost", [2, 1], &[0.015625, 0.125]);
    expect_tensor(object(&sales_only), "InitPort", [2, 1], &[0.5, 0.25]);
    let cleared = set_costs(
        &runtime,
        &[
            sales_only.value().clone(),
            empty.clone(),
            empty.clone(),
            empty,
        ],
    )
    .unwrap();
    expect_tensor(object(&cleared), "InitPort", [0, 0], &[]);
    let [ret, _] = measure(
        &runtime,
        &cleared,
        &rebalanced,
        evaluation::Measure::Return,
        1,
    )
    .unwrap();
    check(ret, [3, 1], &[0.140625, 0.1328125, 0.171875]);
    let default_holdings = run(
        &runtime,
        &[
            Value::string("NumAssets"),
            Value::Num(2.),
            Value::string("AssetMean"),
            Value::Num(0.125),
            Value::string("BuyCost"),
            Value::Num(0.0625),
        ],
    )
    .unwrap();
    expect_tensor(object(&default_holdings), "InitPort", [2, 1], &[0., 0.]);
    let [ret, _] = measure(
        &runtime,
        &default_holdings,
        &tensor([2, 1], &[0.5, 0.25]),
        evaluation::Measure::Return,
        1,
    )
    .unwrap();
    check(ret, [1, 1], &[0.046875]);
    {
        let _scope = runtime.enter();
        let warnings = crate::warning_store::take_all();
        assert_eq!(warnings.len(), 1);
        assert_eq!(
            warnings[0].identifier,
            "RunMat:Portfolio:DefaultInitialHoldings"
        );
    }
    let [risk, not_requested] = measure(
        &runtime,
        &cash_proxy,
        &tensor([2, 1], &[f64::MAX / 2., 0.]),
        evaluation::Measure::Moments,
        1,
    )
    .unwrap();
    check(risk, [1, 1], &[f64::MAX / 2.]);
    assert!(not_requested.is_none());
    for malformed in [
        tensor([1, 2], &[0.5, 0.5]),
        tensor([2, 1], &[0.5, f64::NAN]),
        tensor([2, 0], &[]),
    ] {
        assert!(measure(
            &runtime,
            &cash_proxy,
            &malformed,
            evaluation::Measure::Return,
            1
        )
        .is_err());
    }
    // Interior, below range, above range, then the repeated interior target.
    // Preserve column order, and compute all trades against the same InitPort.
    let targets = tensor([1, 4], &[0.21875, 0.0625, 0.5, 0.21875]);
    let [weights, purchases, sales] = block_on(frontier::estimate_by_return(
        &runtime,
        original.value(),
        &targets,
        3,
    ))
    .unwrap();
    check(weights, [2, 4], &[0.25, 0.75, 0.8, 0.2, 0., 1., 0.25, 0.75]);
    check(purchases, [2, 4], &[0., 0.25, 0.3, 0., 0., 0.5, 0., 0.25]);
    check(sales, [2, 4], &[0.25, 0., 0., 0.3, 0.5, 0., 0.25, 0.]);
    {
        let _scope = runtime.enter();
        let warnings = crate::warning_store::take_all();
        assert_eq!(warnings.len(), 1);
        assert_eq!(
            warnings[0].identifier,
            "RunMat:Portfolio:TargetReturnOutOfRange"
        );
    }
    for invalid_target in [
        tensor([2, 2], &[0.125; 4]),
        tensor([0, 0], &[]),
        Value::Num(f64::NAN),
    ] {
        assert!(block_on(frontier::estimate_by_return(
            &runtime,
            original.value(),
            &invalid_target,
            1,
        ))
        .is_err());
    }
    let [weights, purchases, sales] = block_on(frontier::estimate_frontier(
        &runtime,
        original.value(),
        Some(&Value::Num(3.)),
        3,
    ))
    .unwrap();
    // Gross returns .15, .20, .25 are evenly spaced. Invested weight
    // changes by the same amount here because the budget is exactly one.
    check(weights, [2, 3], &[0.8, 0.2, 0.4, 0.6, 0., 1.]);
    check(purchases, [2, 3], &[0.3, 0., 0., 0.1, 0., 0.5]);
    check(sales, [2, 3], &[0., 0.3, 0.1, 0., 0.5, 0.]);
    let [weights, purchases, sales] = block_on(frontier::estimate_frontier(
        &runtime,
        original.value(),
        Some(&Value::Num(1.)),
        1,
    ))
    .unwrap();
    check(weights, [2, 1], &[0.8, 0.2]);
    assert!(purchases.is_none() && sales.is_none());

    // All allocations have zero expected return, but variance still gives
    // a unique minimum-risk point. All ten default columns select it.
    let flat = set_moments(&runtime, &[original.value().clone(), Value::Num(0.)]).unwrap();
    let [weights, _, _] =
        block_on(frontier::estimate_frontier(&runtime, flat.value(), None, 1)).unwrap();
    check(weights, [2, 10], &[0.8, 0.2].repeat(10));
    for invalid_count in [
        Value::Num(0.),
        Value::Num(-1.),
        Value::Num(2.5),
        Value::Num(f64::INFINITY),
        Value::Num(f64::MAX),
        tensor([1, 2], &[1., 2.]),
    ] {
        assert!(block_on(frontier::estimate_frontier(
            &runtime,
            original.value(),
            Some(&invalid_count),
            1,
        ))
        .is_err());
    }
    // Sum >= .5 and per-asset upper bound .3: both must bind.
    let box_constraints = set_bounds(
        &runtime,
        &[original.value().clone(), Value::Num(0.), Value::Num(0.3)],
    )
    .unwrap();
    let adjusted = set_budget(
        &runtime,
        &[
            box_constraints.value().clone(),
            Value::Num(0.5),
            Value::Num(1.),
        ],
    )
    .unwrap();
    let min = Value::string("Min");
    let max = Value::CharArray(CharArray::new_row("Max"));
    let [weights, purchases, sales] = block_on(frontier::estimate(
        &runtime,
        adjusted.value(),
        Some(&min),
        1,
    ))
    .unwrap();
    check(weights, [2, 1], &[0.3, 0.2]);
    assert!(purchases.is_none() && sales.is_none());

    // The rate on idle cash exceeds both means. Max invests only the
    // minimum budget, giving priority to the asset with the higher mean.
    let with_cash = run(
        &runtime,
        &[
            adjusted.value().clone(),
            Value::string("rfr"),
            Value::Num(0.375),
            Value::string("InitPort"),
            tensor([0, 0], &[]),
        ],
    )
    .unwrap();
    let [weights, purchases, sales] = block_on(frontier::estimate(
        &runtime,
        with_cash.value(),
        Some(&max),
        3,
    ))
    .unwrap();
    check(weights, [2, 1], &[0.2, 0.3]);
    check(purchases, [2, 1], &[0.2, 0.3]);
    check(sales, [2, 1], &[0.0, 0.0]);
    let targets = tensor([2, 1], &[0.28125, 0.28125]);
    let [weights, purchases, sales] = block_on(frontier::estimate_by_return(
        &runtime,
        with_cash.value(),
        &targets,
        1,
    ))
    .unwrap();
    check(weights, [2, 2], &[0.25; 4]);
    assert!(purchases.is_none() && sales.is_none());

    // Fixed risky budget still leaves constant cash. The target row must
    // keep the authored risky budget equality as well as cash conservation.
    let fixed_cash = run(
        &runtime,
        &[
            original.value().clone(),
            Value::string("budget"),
            Value::Num(0.5),
            Value::string("rfr"),
            Value::Num(0.375),
        ],
    )
    .unwrap();
    let [weights, _, _] = block_on(frontier::estimate_by_return(
        &runtime,
        fixed_cash.value(),
        &Value::Num(0.296875),
        1,
    ))
    .unwrap();
    check(weights, [2, 1], &[0.125, 0.375]);

    // Author a dense equality before specifying moments: A's exact column
    // count owns NumAssets. Retain a sparse inequality and expand its scalar
    // RHS to two rows. Both solvers must honor the independent constraints.
    let a = tensor([1, 3], &[0., 0., 1.]);
    let ai = Value::SparseTensor(
        runmat_value::SparseTensor::new(2, 3, vec![0, 1, 2, 2], vec![1, 0], vec![-1., 1.]).unwrap(),
    );
    let empty = run(&runtime, &[]).unwrap();
    let eq = add_linear(
        &runtime,
        &[empty.value().clone(), a.clone(), Value::Num(0.25)],
        linear::Kind::Equality,
    )
    .unwrap();
    let constrained = set_linear(
        &runtime,
        &[eq.value().clone(), ai.clone(), Value::Num(0.25)],
        linear::Kind::Inequality,
    )
    .unwrap();
    assert_eq!(
        object(&constrained).property("NumAssets"),
        Some(&Value::Num(3.))
    );
    assert_eq!(object(&constrained).property("AEquality"), Some(&a));
    assert_eq!(object(&constrained).property("AInequality"), Some(&ai));
    expect_tensor(object(&constrained), "bInequality", [2, 1], &[0.25, 0.25]);
    let args = receiver_args(&constrained);
    let [matrix, rhs] = linear::get(&runtime, args, linear::Kind::Equality, 2).unwrap();
    check(matrix, [1, 3], &[0., 0., 1.]);
    check(rhs, [1, 1], &[0.25]);
    let [matrix, rhs] = linear::get(&runtime, args, linear::Kind::Inequality, 1).unwrap();
    assert_eq!(matrix.unwrap().value(), &ai);
    assert!(rhs.is_none());
    for (matrix, rhs) in [
        (tensor([0, 0], &[]), Value::Num(0.25)),
        (a.clone(), tensor([0, 0], &[])),
        (tensor([1, 2], &[0., 1.]), Value::Num(0.25)),
        (a.clone(), tensor([2, 1], &[0.25; 2])),
    ] {
        assert!(set_linear(
            &runtime,
            &[constrained.value().clone(), matrix, rhs],
            linear::Kind::Equality,
        )
        .is_err());
    }
    let authored = run(
        &runtime,
        &[
            constrained.value().clone(),
            Value::string("mean"),
            tensor([3, 1], &[0.125, 0.375, 0.25]),
            Value::string("covar"),
            tensor([3, 1], &[1., 8., 4.]),
            Value::string("lb"),
            Value::Num(-0.125),
            Value::string("ub"),
            Value::Num(0.625),
            Value::string("budget"),
            Value::Num(0.75),
        ],
    )
    .unwrap();
    let full = set_defaults(&runtime, &[authored.value().clone(), Value::Num(3.)]).unwrap();
    expect_tensor(object(&authored), "UpperBound", [3, 1], &[0.625; 3]);
    expect_tensor(object(&full), "LowerBound", [3, 1], &[0.; 3]);
    expect_tensor(object(&full), "UpperBound", [0, 0], &[]);
    assert_eq!(
        object(&authored).property("UpperBudget"),
        Some(&Value::Num(0.75))
    );
    for property in ["LowerBudget", "UpperBudget"] {
        assert_eq!(object(&full).property(property), Some(&Value::Num(1.)));
    }
    for property in [
        "AssetMean",
        "AssetCovar",
        "AEquality",
        "bEquality",
        "bInequality",
    ] {
        let (Some(Value::Tensor(old)), Some(Value::Tensor(new))) = (
            object(&authored).property(property),
            object(&full).property(property),
        ) else {
            panic!("retained tensor {property}");
        };
        assert_eq!(
            old.as_f64_slice().unwrap().as_ptr(),
            new.as_f64_slice().unwrap().as_ptr()
        );
    }
    assert_eq!(object(&full).property("AInequality"), Some(&ai));
    let [weights, _, _] = block_on(frontier::estimate(&runtime, full.value(), None, 1)).unwrap();
    check(weights, [3, 2], &[2. / 3., 1. / 12., 0.25, 0.5, 0.25, 0.25]);
    let [weights, _, _] = block_on(frontier::estimate_by_return(
        &runtime,
        full.value(),
        &Value::Num(0.203125),
        1,
    ))
    .unwrap();
    check(weights, [3, 1], &[0.5625, 0.1875, 0.25]);
    let equality_appended = add_linear(
        &runtime,
        &[
            full.value().clone(),
            tensor([1, 3], &[0., 1., 0.]),
            Value::Num(0.125),
        ],
        linear::Kind::Equality,
    )
    .unwrap();
    expect_tensor(
        object(&equality_appended),
        "AEquality",
        [2, 3],
        &[0., 0., 0., 1., 1., 0.],
    );
    expect_tensor(
        object(&equality_appended),
        "bEquality",
        [2, 1],
        &[0.25, 0.125],
    );
    let [weights, _, _] = block_on(frontier::estimate(
        &runtime,
        equality_appended.value(),
        None,
        1,
    ))
    .unwrap();
    check(weights, [3, 2], &[0.625, 0.125, 0.25, 0.625, 0.125, 0.25]);

    let limited = add_linear(
        &runtime,
        &[
            full.value().clone(),
            tensor([1, 3], &[1., 0., 0.]),
            Value::Num(0.625),
        ],
        linear::Kind::Inequality,
    )
    .unwrap();
    let last_row = Value::SparseTensor(
        runmat_value::SparseTensor::new(1, 3, vec![0, 0, 1, 1], vec![0], vec![1.]).unwrap(),
    );
    let limited = add_linear(
        &runtime,
        &[limited.value().clone(), last_row, Value::Num(0.1875)],
        linear::Kind::Inequality,
    )
    .unwrap();
    let Some(Value::SparseTensor(matrix)) = object(&limited).property("AInequality") else {
        panic!("mixed and sparse constraint appends must retain CSC storage");
    };
    assert_eq!((matrix.rows, matrix.cols), (4, 3));
    assert_eq!(&matrix.col_ptrs[..], &[0, 2, 4, 4]);
    assert_eq!(&matrix.row_indices[..], &[1, 2, 0, 3]);
    assert_eq!(matrix.as_f64_slice(), Some(&[-1., 1., 1., 1.][..]));
    expect_tensor(
        object(&limited),
        "bInequality",
        [4, 1],
        &[0.25, 0.25, 0.625, 0.1875],
    );
    let [weights, _, _] = block_on(frontier::estimate(&runtime, limited.value(), None, 1)).unwrap();
    check(weights, [3, 2], &[0.625, 0.125, 0.25, 0.5625, 0.1875, 0.25]);
    assert_eq!(object(&full).property("AInequality"), Some(&ai));
    let no_change = add_linear(
        &runtime,
        &[
            limited.value().clone(),
            tensor([0, 0], &[]),
            tensor([0, 0], &[]),
        ],
        linear::Kind::Inequality,
    )
    .unwrap();
    assert_eq!(no_change.value(), limited.value());
    assert!(add_linear(
        &runtime,
        &[
            limited.value().clone(),
            tensor([1, 2], &[1., 0.]),
            Value::Num(0.5),
        ],
        linear::Kind::Inequality,
    )
    .is_err());
    let changed = set_linear(
        &runtime,
        &[full.value().clone(), a.clone(), Value::Num(0.125)],
        linear::Kind::Equality,
    )
    .unwrap();
    let [weights, _, _] =
        block_on(frontier::estimate(&runtime, changed.value(), Some(&max), 1)).unwrap();
    check(weights, [3, 1], &[0.625, 0.25, 0.125]);
    expect_tensor(object(&full), "bEquality", [1, 1], &[0.25]);
    let cleared = set_linear(
        &runtime,
        &[
            changed.value().clone(),
            tensor([0, 0], &[]),
            tensor([0, 0], &[]),
        ],
        linear::Kind::Equality,
    )
    .unwrap();
    assert_eq!(
        object(&cleared).property("NumAssets"),
        Some(&Value::Num(3.))
    );
    assert_eq!(object(&cleared).property("AInequality"), Some(&ai));
    let [matrix, rhs] =
        linear::get(&runtime, receiver_args(&cleared), linear::Kind::Equality, 2).unwrap();
    check(matrix, [0, 0], &[]);
    check(rhs, [0, 0], &[]);
    let cash_with_rows = run(
        &runtime,
        &[
            full.value().clone(),
            Value::string("LowerBudget"),
            Value::Num(0.5),
            Value::string("RiskFreeRate"),
            Value::Num(0.5),
        ],
    )
    .unwrap();
    let [weights, _, _] = block_on(frontier::estimate(
        &runtime,
        cash_with_rows.value(),
        Some(&max),
        1,
    ))
    .unwrap();
    check(weights, [3, 1], &[0., 0.25, 0.25]);

    // A weighted authored equality, not a plain sum budget, is the only upper
    // enclosure for this long-only portfolio. Both shares one no-ray proof.
    let by_linear = run(
        &runtime,
        &[
            original.value().clone(),
            Value::string("budget"),
            tensor([0, 0], &[]),
            Value::string("AEquality"),
            tensor([1, 2], &[1., 3.]),
            Value::string("bEquality"),
            Value::Num(1.),
        ],
    )
    .unwrap();
    let [weights, _, _] =
        block_on(frontier::estimate(&runtime, by_linear.value(), None, 1)).unwrap();
    check(weights, [2, 2], &[4. / 13., 3. / 13., 1., 0.]);

    for (key, value, expected) in [
        // The risk optimum still exists, but the second coordinate can grow
        // along an exactly feasible normalized recession direction.
        (
            "AEquality",
            tensor([1, 2], &[1., 0.]),
            "RunMat:Portfolio:UnboundedSet",
        ),
        (
            "LowerBound",
            tensor([0, 0], &[]),
            "RunMat:Portfolio:UnsupportedCompactness",
        ),
    ] {
        let model = run(
            &runtime,
            &[by_linear.value().clone(), Value::string(key), value],
        )
        .unwrap();
        let error = block_on(frontier::estimate(&runtime, model.value(), Some(&min), 1))
            .err()
            .expect("no endpoint without a compactness certificate");
        assert_eq!(error.identifier(), Some(expected));
    }
    for (args, expected) in [
        (
            vec![
                full.value().clone(),
                Value::string("be"),
                tensor([0, 0], &[]),
            ],
            "both its matrix",
        ),
        (
            vec![
                full.value().clone(),
                Value::string("bi"),
                tensor([3, 1], &[1., 1., 1.]),
            ],
            "one value per row",
        ),
        (
            vec![
                full.value().clone(),
                Value::string("ae"),
                tensor([1, 2], &[1., 1.]),
            ],
            "column count differs",
        ),
    ] {
        let error = run(&runtime, &args)
            .err()
            .expect("inconsistent authored update");
        assert!(error.message().contains(expected), "{}", error.message());
    }

    for (key, value, choice, expected) in [
        (
            "covar",
            tensor([2, 2], &[1.0, 2.0, 2.0, 1.0]),
            &max,
            "RunMat:Portfolio:Nonconvex",
        ),
        ("lb", Value::Num(0.8), &max, "RunMat:Portfolio:Infeasible"),
        (
            "lb",
            tensor([0, 0], &[]),
            &min,
            "RunMat:Portfolio:UnboundedSet",
        ),
    ] {
        let model = run(
            &runtime,
            &[original.value().clone(), Value::string(key), value],
        )
        .unwrap();
        let error = block_on(frontier::estimate(&runtime, model.value(), Some(choice), 1))
            .err()
            .expect("invalid original model cannot publish weights");
        assert_eq!(error.identifier(), Some(expected));
    }
    assert!(block_on(frontier::estimate(
        &runtime,
        original.value(),
        Some(&Value::string("MinMax")),
        1,
    ))
    .is_err());
}
