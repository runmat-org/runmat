use super::*;
use crate::builtins::common::shape::value_dimensions_borrowed;
use crate::context::RuntimeContext;
use crate::execution::structure::construct_struct_from_fields_in_optional_context as structure;

// The public struct holds only user values. Keep the per-variable flags on
// the table itself so assignments to Properties cannot change a scope.
const FLAGS: &str = "__runmat_custom_property_scopes";
const CUSTOM: &str = "CustomProperties";

fn state<'a>(
    table: &'a ObjectInstance,
    props: &'a StructValue,
) -> BuiltinResult<Option<(&'a StructValue, &'a StructValue)>> {
    match (table.properties().get(FLAGS), props.fields.get(CUSTOM)) {
        (None, None) => Ok(None),
        (Some(Value::Struct(flags)), Some(Value::Struct(values)))
            if flags.fields.len() == values.fields.len()
                && flags
                    .fields
                    .iter()
                    .all(|(k, v)| matches!(v, Value::Bool(_)) && values.fields.contains_key(k)) =>
        {
            Ok(Some((flags, values)))
        }
        _ => Err(invalid_variable(
            "use addprop or rmprop to change custom property names",
        )),
    }
}

pub(super) fn validate(table: &ObjectInstance, props: &StructValue) -> BuiltinResult<()> {
    let Some((flags, values)) = state(table, props)? else {
        return Ok(());
    };
    let width = table_width(table)?;
    for (name, scope) in flags.fields.iter() {
        if matches!(scope, Value::Bool(true)) {
            let value = values.fields.get(name).unwrap();
            let shape = value_dimensions_borrowed(value)?;
            let dims = shape.as_slice();
            if dims != [0, 0] && dims != [1, width] && dims != [width, 1] {
                return Err(invalid_variable(format!(
                    "custom property {name} requires one value per variable"
                )));
            }
        }
    }
    Ok(())
}

fn install(
    runtime: Option<&RuntimeContext>,
    table: &mut ObjectInstance,
    flags: &Value,
    values: &Value,
) -> BuiltinResult<()> {
    let props = table_public_properties(table)?;
    let (props, _root) = replace_struct_fields(runtime, &props, &[(CUSTOM, values.clone())])?;
    let props = Value::Struct(props);
    replace_table_properties(
        runtime,
        table,
        [
            (FLAGS, flags),
            (TABLE_PROPERTIES_FIELD, &props),
            (PROPERTIES_MEMBER, &props),
        ]
        .into_iter(),
    )
}

pub(in crate::builtins::table) fn edit(
    runtime: Option<&RuntimeContext>,
    table: &mut ObjectInstance,
    names: &[String],
    types: Option<&[String]>,
) -> BuiltinResult<()> {
    let props = table_public_properties(table)?;
    let mut fields = Vec::new();
    if let Some((flags, values)) = state(table, &props)? {
        for (k, v) in flags.fields.iter() {
            fields.push((k, v.clone(), values.fields.get(k).unwrap().clone()));
        }
    }
    for (i, name) in names.iter().enumerate() {
        let existing = fields.iter().position(|(k, _, _)| *k == name.as_str());
        if let Some(types) = types {
            if existing.is_some() || !crate::builtins::common::identifiers::is_valid_varname(name) {
                return Err(invalid_argument(format!(
                    "invalid or duplicate property name {name}"
                )));
            }
            let variable = match types[i].to_ascii_lowercase().as_str() {
                "table" => false,
                "variable" => true,
                _ => {
                    return Err(invalid_argument(
                        "expected table or variable property scope",
                    ))
                }
            };
            fields.push((
                name.as_str(),
                Value::Bool(variable),
                Value::Tensor(Tensor::zeros2(0, 0)),
            ));
        } else {
            fields.remove(
                existing
                    .ok_or_else(|| invalid_argument(format!("unknown custom property {name}")))?,
            );
        }
    }
    let flags = structure(runtime, fields.iter().map(|(name, f, _)| (*name, f)))?;
    let values = structure(runtime, fields.iter().map(|(name, _, v)| (*name, v)))?;
    install(runtime, table, flags.value(), values.value())
}

pub(in crate::builtins::table) fn project(
    runtime: Option<&RuntimeContext>,
    source: &ObjectInstance,
    target: &mut ObjectInstance,
    order: &[Option<usize>],
) -> BuiltinResult<()> {
    let Some(flags) = source.properties().get(FLAGS) else {
        return Ok(());
    };
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "table",
        "custom property projection requires an unrestricted workspace",
    )?;
    let props = table_public_properties(source)?;
    let Some((scopes, values)) = state(source, &props)? else {
        return Ok(());
    };
    let width = table_width(source)?;
    let mut fields = Vec::new();
    for (key, v) in values.fields.iter() {
        let projected = if matches!(scopes.fields.get(key), Some(Value::Bool(true))) {
            reorder(runtime, v, width, order)?
        } else {
            v.clone()
        };
        fields.push((key, projected));
    }
    let result = structure(runtime, fields.iter().map(|(k, v)| (*k, v)))?;
    install(runtime, target, flags, result.value())
}

fn reorder(
    runtime: Option<&RuntimeContext>,
    v: &Value,
    width: usize,
    order: &[Option<usize>],
) -> BuiltinResult<Value> {
    use crate::indexing::{plan, selectors::SliceSelector, value};
    let dims = value_dimensions_borrowed(v)?;
    let dims = dims.as_slice();
    if dims == [0, 0] {
        return Ok(v.clone());
    }
    let axis = usize::from(dims.first() == Some(&1));
    let mut shape = dims.to_vec();
    let mut input = v.clone();
    if order.contains(&None) {
        shape[axis] = width + 1;
        input = match input {
            Value::Tensor(mut t) => {
                t.resize_zeroed_for_shape(shape.clone())
                    .map_err(invalid_variable)?;
                Value::Tensor(t)
            }
            Value::Num(x) => {
                let mut data = vec![0.; width + 1];
                data[0] = x;
                Value::Tensor(Tensor::new(data, shape.clone()).map_err(invalid_variable)?)
            }
            Value::StringArray(a) => {
                let mut data = a.data().to_vec();
                data.push(runmat_value::StringElement::Missing);
                Value::StringArray(
                    StringArray::from_elements_unbounded(data, shape.clone())
                        .map_err(invalid_variable)?,
                )
            }
            Value::String(x) => Value::StringArray(
                StringArray::from_elements_unbounded(
                    vec![x, runmat_value::StringElement::Missing],
                    shape.clone(),
                )
                .map_err(invalid_variable)?,
            ),
            Value::Cell(a) => {
                let mut data = a.data().to_vec();
                data.push(Value::Tensor(Tensor::zeros2(0, 0)));
                Value::Cell(CellArray::new(data, shape[0], shape[1]).map_err(invalid_variable)?)
            }
            Value::LogicalArray(a) => {
                let mut data = a.data.to_vec();
                data.push(0);
                Value::LogicalArray(
                    LogicalArray::new(data, shape.clone()).map_err(invalid_variable)?,
                )
            }
            Value::Bool(x) => Value::LogicalArray(
                LogicalArray::new(vec![u8::from(x), 0], shape.clone()).map_err(invalid_variable)?,
            ),
            _ => {
                return Err(invalid_variable(
                    "cannot add a default value for this custom property class",
                ))
            }
        };
    }
    let indices = order
        .iter()
        .map(|i| i.unwrap_or(width) + 1)
        .collect::<Vec<_>>();
    let mut selectors = [SliceSelector::Colon, SliceSelector::Colon];
    selectors[axis] = SliceSelector::Indices(indices.into());
    let plan = match runtime {
        Some(ctx) => plan::build_index_plan_in_context(ctx, &selectors, 2, &shape),
        None => plan::build_index_plan(&selectors, 2, &shape),
    }?;
    value::read_with_plan_in_context(runtime, input, &plan)
}

pub(super) fn has_properties(table: &ObjectInstance) -> bool {
    table.properties().get(FLAGS).is_some()
}
