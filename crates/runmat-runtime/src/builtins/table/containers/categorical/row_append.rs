//! Select a categorical dictionary across all batches, then recode only retained rows.
use super::*;
use crate::context::RuntimeContext;
use std::collections::HashMap;

pub(in crate::builtins::table) struct CategoricalRowAppend {
    ordinal: bool,
    protected: bool,
    observed: bool,
    trailing: Vec<usize>,
    categories: Vec<String>,
    positions: HashMap<String, usize>,
}

impl CategoricalRowAppend {
    pub(in crate::builtins::table) fn new(object: &ObjectInstance) -> BuiltinResult<Self> {
        let (ordinal, protected, shape) = layout(object)?;
        Ok(Self {
            ordinal,
            protected,
            observed: false,
            trailing: trailing_shape(shape),
            categories: Vec::new(),
            positions: HashMap::new(),
        })
    }

    pub(in crate::builtins::table) async fn observe(
        &mut self,
        runtime: &RuntimeContext,
        object: &ObjectInstance,
    ) -> BuiltinResult<usize> {
        let (ordinal, protected, shape) = layout(object)?;
        if ordinal != self.ordinal
            || protected != self.protected
            || trailing_shape(shape) != self.trailing
        {
            return Err(invalid_variable(
                "categorical row batches changed ordering, protection or trailing shape",
            ));
        }
        let view = categorical_label_view(object)?;
        let dictionary = view.checked_dictionary(Some(runtime)).await?;
        let mut cooperation = runtime.cpu_cooperation();
        if self.protected && self.observed {
            if dictionary.len() != self.categories.len() {
                return Err(invalid_variable(
                    "protected categorical row batches must have the same categories",
                ));
            }
            for (index, category) in dictionary.iter().enumerate() {
                let label = category.as_str().expect("checked dictionary");
                if !self.positions.contains_key(label)
                    || (self.ordinal && self.categories[index] != label)
                {
                    return Err(invalid_variable(
                        "protected categorical row batches changed categories or ordinal order",
                    ));
                }
                cooperation
                    .checkpoint(1)
                    .await
                    .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
            }
        } else {
            for category in dictionary {
                let label = category.as_str().expect("checked dictionary");
                if !self.positions.contains_key(label) {
                    let code = self.categories.len() + 1;
                    self.positions.insert(label.to_owned(), code);
                    self.categories.push(label.to_owned());
                }
                cooperation
                    .checkpoint(1)
                    .await
                    .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
            }
        }
        // Reject malformed code storage even in a batch the suffix drops.
        for index in 0..view.len() {
            view.observation_label_at(index)?;
            cooperation
                .checkpoint(1)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
        }
        self.observed = true;
        Ok(shape[0])
    }

    pub(in crate::builtins::table) async fn finish(
        &self,
        runtime: &RuntimeContext,
        inputs: Vec<Value>,
    ) -> BuiltinResult<Value> {
        let mut batches = Vec::with_capacity(inputs.len());
        let mut cooperation = runtime.cpu_cooperation();
        for input in &inputs {
            let Value::Object(object) = input else {
                return Err(invalid_variable("categorical row payload is missing"));
            };
            let view = categorical_label_view(object)?;
            let mut codes = Vec::with_capacity(view.len());
            for index in 0..view.len() {
                let code = match view.observation_label_at(index)? {
                    Some(label) => *self.positions.get(label).ok_or_else(|| {
                        invalid_variable("categorical row is outside the admitted dictionary")
                    })? as f64,
                    None => f64::NAN,
                };
                codes.push(code);
                cooperation
                    .checkpoint(1)
                    .await
                    .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
            }
            batches.push(Value::Tensor(
                Tensor::new(codes, view.shape().to_vec()).map_err(invalid_variable)?,
            ));
        }
        let Value::Tensor(codes) =
            crate::builtins::array::shape::vertcat::concatenate_host_values(batches)?
        else {
            return Err(invalid_variable(
                "categorical row append did not return a code tensor",
            ));
        };
        categorical_object_from_code_tensor(
            codes,
            self.categories.clone(),
            CATEGORICAL_CLASS,
            self.ordinal,
            self.protected,
        )
    }
}

fn layout(object: &ObjectInstance) -> BuiltinResult<(bool, bool, &[usize])> {
    if !object.is_class(CATEGORICAL_CLASS)
        || object.property_count() != 4
        || object.dynamic_property_count() != 0
    {
        return Err(invalid_variable(
            "categorical row append requires canonical storage",
        ));
    }
    let (Some(Value::Bool(ordinal)), Some(Value::Bool(protected))) =
        (object.property("Ordinal"), object.property("Protected"))
    else {
        return Err(invalid_variable(
            "categorical row ordering or protection is missing",
        ));
    };
    let codes = row_codes(object)?;
    if (*ordinal && !*protected) || codes.shape().len() < 2 {
        return Err(invalid_variable("invalid categorical row layout"));
    }
    Ok((*ordinal, *protected, codes.shape()))
}

fn trailing_shape(shape: &[usize]) -> Vec<usize> {
    let mut trailing = shape[1..].to_vec();
    while trailing.len() > 1 && trailing.last() == Some(&1) {
        trailing.pop();
    }
    trailing
}
