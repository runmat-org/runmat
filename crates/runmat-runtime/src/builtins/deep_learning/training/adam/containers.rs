//! Adam over parameter containers: a dlnetwork (its Learnables), Learnables
//! tables, structs and cell arrays. The leaves run the numeric Adam update;
//! the traversal is the one `dlupdate` uses.
//! https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/adamupdate.html
use super::*;
use crate::builtins::deep_learning::model;
use crate::builtins::deep_learning::training::dlupdate::{update_parameter_trees, LeafUpdate};

/// `[netUpdated,averageGrad,averageSqGrad] = adamupdate(net,grad,averageGrad,averageSqGrad,iteration,...)`
/// and the same call on Learnables tables, structs and cell arrays. For a
/// dlnetwork the updated Learnables are written back into the network and the
/// moment outputs are Learnables-shaped tables.
pub(super) async fn adamupdate_tree(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if !(5..=9).contains(&args.len()) {
        return Err(deep_learning_error(
            "adamupdate",
            "adamupdate: expected 5 to 9 positional arguments",
        ));
    }
    let values = args.iter().cloned().collect::<Vec<_>>();
    let network = match &values[0] {
        Value::Object(object) if model::is_deep_learning_network_object(object) => {
            Some(object.clone())
        }
        _ => None,
    };
    let parameters = match &network {
        Some(object) => model::project_learnables(object, "adamupdate")?,
        None => values[0].clone(),
    };
    let fresh_average = is_empty_moment(&values[2]);
    let fresh_square = is_empty_moment(&values[3]);
    let gradient = values[1].clone();
    let trees = [
        parameters,
        gradient.clone(),
        if fresh_average {
            gradient.clone()
        } else {
            values[2].clone()
        },
        if fresh_square {
            gradient
        } else {
            values[3].clone()
        },
    ];
    let update = LeafUpdate::Adam {
        controls: &values[4..],
        fresh_average,
        fresh_square,
    };
    let mut outputs = update_parameter_trees(runtime, &update, &trees, 3)
        .await?
        .into_iter();
    let (Some(mut updated), Some(average_grad), Some(average_sq_grad)) =
        (outputs.next(), outputs.next(), outputs.next())
    else {
        return Err(deep_learning_error(
            "adamupdate",
            "adamupdate: parameter traversal did not return three outputs",
        ));
    };
    if let Some(object) = network {
        updated = model::apply_learnables(object, updated, "adamupdate")?;
    }
    match crate::output_count::current_output_count() {
        None => Ok(updated),
        Some(0) => Ok(Value::output_list(Vec::new())),
        Some(1) => Ok(Value::output_list(vec![updated])),
        Some(2) => Ok(Value::output_list(vec![updated, average_grad])),
        Some(3) => Ok(Value::output_list(vec![
            updated,
            average_grad,
            average_sq_grad,
        ])),
        Some(requested) => Err(deep_learning_error(
            "adamupdate",
            format!("adamupdate: requested {requested} outputs, but at most 3 are supported"),
        )),
    }
}

fn is_empty_moment(value: &Value) -> bool {
    match value {
        Value::Tensor(tensor) => tensor.is_empty(),
        Value::LogicalArray(array) => array.data.is_empty(),
        _ => false,
    }
}

/// One leaf of a container update: `values` is `{parameters, grad,
/// averageGrad, averageSqGrad}`, a fresh moment is passed to the numeric
/// update as `[]`, and the three updated arrays are returned.
pub(in crate::builtins::deep_learning) async fn adam_leaf_values(
    runtime: Option<&crate::context::RuntimeContext>,
    values: &[Value],
    controls: &[Value],
    fresh_average: bool,
    fresh_square: bool,
) -> BuiltinResult<[Value; 3]> {
    let empty = || Value::Tensor(Tensor::zeros(vec![0, 0]));
    let mut leaf = Vec::with_capacity(4 + controls.len());
    leaf.push(values[0].clone());
    leaf.push(values[1].clone());
    leaf.push(if fresh_average {
        empty()
    } else {
        values[2].clone()
    });
    leaf.push(if fresh_square {
        empty()
    } else {
        values[3].clone()
    });
    leaf.extend(controls.iter().cloned());
    let args = crate::call::BuiltinArguments::from_borrowed(&leaf, runtime)?;
    if leaf
        .iter()
        .any(|value| matches!(value, Value::GpuTensor(_)))
    {
        preflight_adam_host_operands(args.view())?;
        if let Some(eval) = try_adamupdate_gpu(args.view())? {
            return Ok(eval.into_values());
        }
        let gathered = gather_args(args, runtime).await?;
        return evaluate_adamupdate(AdamUpdateArgs::parse(gathered)?)
            .map(AdamUpdateEval::into_values);
    }
    evaluate_adamupdate(AdamUpdateArgs::parse(args)?).map(AdamUpdateEval::into_values)
}
