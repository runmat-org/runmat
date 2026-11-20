//! Select variables and publish tabular transformations in the original table.

use super::{bins, invalid, observation_groups, rows, Controls, GroupColumn, Method};
use crate::builtins::table::{
    parse_data_variable_selector, publish_variable_changes, table_height,
    table_variable_names_from_object, table_variables_ref,
};
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::BuiltinResult;
use runmat_value::{ObjectInstance, Value};

pub(super) async fn transform(
    runtime: Option<&RuntimeContext>,
    source: &ObjectInstance,
    group_selector: &Value,
    controls: &Controls<'_>,
    method: &Method,
) -> BuiltinResult<RootedValue> {
    let names = table_variable_names_from_object(source)?;
    let grouping = parse_data_variable_selector(runtime, group_selector, source, &names).await?;
    let selected = match controls.data {
        Some(selector) => parse_data_variable_selector(runtime, selector, source, &names).await?,
        None => names
            .iter()
            .filter(|name| !grouping.contains(name))
            .cloned()
            .collect(),
    };
    if selected.iter().any(|name| grouping.contains(name)) {
        return Err(invalid(
            "grouptransform: a grouping variable cannot also be a data variable",
        ));
    }
    let variables = table_variables_ref(source)?
        .ok_or_else(|| invalid("grouptransform: table variables are missing"))?;
    let find = |name: &str| {
        variables
            .fields
            .get(name)
            .ok_or_else(|| invalid(format!("grouptransform: unknown variable '{name}'")))
    };
    let mut columns = Vec::with_capacity(grouping.len());
    for name in &grouping {
        let value = crate::gather_if_needed_async(find(name)?).await?;
        columns.push(
            GroupColumn::vector(name.clone(), value).map_err(|cause| {
                cause.attach(invalid("grouptransform: invalid grouping variable"))
            })?,
        );
    }
    let prepared = bins::prepare(runtime, columns, controls, true).await?;
    let index = observation_groups(&prepared.columns, table_height(source)?)?;
    let mut results = Vec::with_capacity(selected.len());
    for name in selected {
        let input = RootedValue::in_optional_context(
            crate::gather_if_needed_async(find(&name)?).await?,
            runtime,
        )?;
        let result = rows::transform(runtime, input.value(), &index, method).await?;
        results.push((name, result));
    }
    let mut added = Vec::new();
    let replacements = if controls.replace {
        results.as_slice()
    } else {
        added.extend(
            results
                .iter()
                .map(|(name, result)| (format!("{}_{name}", method.name()), result)),
        );
        &[]
    };
    added.extend(
        prepared
            .labels
            .iter()
            .map(|(name, value)| (name.clone(), value)),
    );
    publish_variable_changes(runtime, source, replacements, &added)
}
