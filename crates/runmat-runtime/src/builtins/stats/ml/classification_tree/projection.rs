use super::*;

pub(super) fn model_object(
    runtime: Option<&crate::context::RuntimeContext>,
    spec: FitSpec,
    fit: TreeFit,
) -> BuiltinResult<Value> {
    let (observation_count, predictor_count) = classification_tree_matrix_dimensions(&spec.x);
    let response_name = Value::string(spec.response_name);
    let predictor_names = string_column(&spec.predictor_names)?;
    let class_names = labels_value(&spec.class_names, spec.class_kind)?;
    let categorical_indices: Vec<f64> = spec
        .categorical
        .iter()
        .enumerate()
        .filter(|(_, flag)| **flag)
        .map(|(index, _)| index as f64 + 1.0)
        .collect();
    let categorical_shape = if categorical_indices.is_empty() {
        vec![0, 0]
    } else {
        vec![1, categorical_indices.len()]
    };
    let categorical = Value::Tensor(Tensor::new(categorical_indices, categorical_shape).map_err(
        |err| {
            fitctree_internal(format!(
                "fitctree: categorical predictor shape error: {err}"
            ))
        },
    )?);
    let (cut_categories, category_sides) = tree_category_values(&fit.nodes)?;
    let mut params = runmat_value::UnboundedStructValueBuilder::new();
    params.insert(
        "MaxNumSplits",
        Value::Num(spec.options.max_num_splits.unwrap_or(0) as f64),
    );
    params.insert("MinLeaf", Value::Num(spec.options.min_leaf_size as f64));
    params.insert("MinParent", Value::Num(spec.options.min_parent_size as f64));
    params.insert(
        "SplitCriterion",
        Value::string(
            match spec.options.split_criterion {
                SplitCriterion::Gdi => "gdi",
                SplitCriterion::Deviance => "deviance",
            }
            .to_string(),
        ),
    );
    let model_parameters = Value::Struct(params.finish());
    let class_kind = Value::string(
        match spec.class_kind {
            LabelKind::Numeric => "numeric",
            LabelKind::Integer(class) => integer_class_name(class),
            LabelKind::Text => "text",
            LabelKind::Logical => "logical",
        }
        .to_string(),
    );
    let fields = [
        ("ResponseName", response_name),
        ("PredictorNames", predictor_names),
        ("ClassNames", class_names),
        ("CategoricalPredictors", categorical),
        ("ScoreTransform", Value::string("none".to_string())),
        ("NumObservations", Value::Num(observation_count as f64)),
        ("NumPredictors", Value::Num(predictor_count as f64)),
        ("X", Value::Tensor(spec.x.clone())),
        ("NumNodes", Value::Num(fit.nodes.len() as f64)),
        ("NumSplits", Value::Num(fit.num_splits as f64)),
        ("ModelParameters", model_parameters),
        ("__RunMatTreeClassKind", class_kind),
        (
            "__RunMatTreeClassNames",
            labels_value(&spec.class_names, spec.class_kind)?,
        ),
        ("__RunMatTreeChildren", tree_children_tensor(&fit.nodes)?),
        ("__RunMatTreePredictor", tree_predictor_tensor(&fit.nodes)?),
        ("__RunMatTreeThreshold", tree_threshold_tensor(&fit.nodes)?),
        ("CutCategories", cut_categories),
        (
            "__RunMatTreeTextLevels",
            text_levels_value(&spec.text_levels)?,
        ),
        ("__RunMatTreeCategorySide", category_sides),
        ("__RunMatTreeNodeClass", tree_class_tensor(&fit.nodes)?),
        (
            "__RunMatTreeNodeProb",
            tree_prob_tensor(&fit.nodes, spec.class_names.len())?,
        ),
    ];
    let borrowed: Vec<(&str, &Value)> = fields.iter().map(|(name, value)| (*name, value)).collect();
    crate::builtins::stats::ml::model_classes::CLASSIFICATION_TREE.construct(runtime, &borrowed)
}

/// `CutCategories` (n-by-2 cell: left and right level values of categorical
/// splits, empty elsewhere) and the hidden routing table used by predict:
/// one row per (node, level, side) with 1-based node and side 1 = left.
fn tree_category_values(nodes: &[Node]) -> BuiltinResult<(Value, Value)> {
    let internal = |err: String| fitctree_internal(format!("fitctree: {err}"));
    let row = |values: &[f64]| -> BuiltinResult<Value> {
        let shape = if values.is_empty() {
            vec![0, 0]
        } else {
            vec![1, values.len()]
        };
        Ok(Value::Tensor(
            Tensor::new(values.to_vec(), shape).map_err(internal)?,
        ))
    };
    let mut cells = Vec::with_capacity(nodes.len() * 2);
    let mut sides: Vec<[f64; 3]> = Vec::new();
    for (index, node) in nodes.iter().enumerate() {
        match &node.categories {
            Some((left, right)) => {
                cells.push(row(left)?);
                cells.push(row(right)?);
                sides.extend(left.iter().map(|level| [index as f64 + 1.0, *level, 1.0]));
                sides.extend(right.iter().map(|level| [index as f64 + 1.0, *level, 2.0]));
            }
            None => {
                cells.push(row(&[])?);
                cells.push(row(&[])?);
            }
        }
    }
    let cut_categories =
        Value::Cell(runmat_value::CellArray::new(cells, nodes.len(), 2).map_err(internal)?);
    let mut data = vec![0.0; sides.len() * 3];
    for (r, entry) in sides.iter().enumerate() {
        for c in 0..3 {
            data[c * sides.len() + r] = entry[c];
        }
    }
    let table = Value::Tensor(Tensor::new(data, vec![sides.len(), 3]).map_err(internal)?);
    Ok((cut_categories, table))
}

/// Levels of text-typed predictors: a 1-by-p cell of string rows (empty
/// for numeric predictors).
fn text_levels_value(levels: &[Vec<String>]) -> BuiltinResult<Value> {
    let cells = levels
        .iter()
        .map(|levels| {
            runmat_value::StringArray::new(levels.clone(), vec![1, levels.len()])
                .map(Value::StringArray)
                .map_err(|err| fitctree_internal(format!("fitctree: {err}")))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let count = cells.len();
    runmat_value::CellArray::new(cells, 1, count)
        .map(Value::Cell)
        .map_err(|err| fitctree_internal(format!("fitctree: {err}")))
}
