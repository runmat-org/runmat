use super::*;
use crate::builtins::table::object::{
    empty_height, remove_obsolete_height, replace_table_properties, validate_tabular_geometry,
    value_row_count, variable_metadata_cell, TextList,
};
use crate::call::FunctionArgumentView;
use crate::context::RuntimeContext;
use runmat_builtins::{VariableEdit, VariableOption};
use runmat_macros::runtime_builtin;

#[runtime_builtin(
    name = "removevars",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn removevars_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    edit_variables(runtime.as_ref(), VariableEdit::Remove, value, rest.view())
}

#[runtime_builtin(
    name = "renamevars",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn renamevars_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    edit_variables(runtime.as_ref(), VariableEdit::Rename, value, rest.view())
}

#[runtime_builtin(
    name = "movevars",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn movevars_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    edit_variables(runtime.as_ref(), VariableEdit::Move, value, rest.view())
}

#[runtime_builtin(
    name = "addvars",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn addvars_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    edit_variables(runtime.as_ref(), VariableEdit::Add, value, rest.view())
}

// Keep column storage and variable metadata on the same permutation. A new
// variable has no source position and therefore starts with empty metadata.
pub(in crate::builtins::table) fn edit_variables(
    runtime: Option<&RuntimeContext>,
    edit: VariableEdit,
    value: Value,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    let table = into_table_object(value, edit.name())?;
    let layout = edit
        .bind(args.len(), |i| scalar_text(args.get(i)?, edit.name()).ok())
        .map_err(|msg| invalid_argument(format!("{}: {msg}", edit.name())))?;
    let arg = |i| {
        args.get(i)
            .ok_or_else(|| invalid_argument("missing variable edit argument"))
    };
    let names = table_variable_names_from_object(&table)?;
    let height = table_height(&table)?;

    let select =
        |selector: &Value| parse_variable_selector_for_object(Some(selector), &table, &names);
    let selected = if edit == VariableEdit::Add {
        vec![]
    } else {
        select(arg(0)?)?
    };
    validate_unique_names(&selected)?;
    let indices = names
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect::<BTreeMap<_, _>>();
    let mut order: Vec<_> = names
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), Some(i)))
        .collect();
    let new_names = layout.names.map(|i| string_list(arg(i)?)).transpose()?;
    match edit {
        VariableEdit::Rename => {
            let replacements = new_names.unwrap_or_default();
            if replacements.len() != selected.len() {
                return Err(invalid_variable(
                    "renamevars: supply one name per selected variable",
                ));
            }
            for (name, new) in selected.iter().zip(replacements) {
                order[indices[name.as_str()]].0 = new;
            }
        }
        VariableEdit::Remove | VariableEdit::Move | VariableEdit::Add => {
            let positions = selected.iter().collect::<HashSet<_>>();
            order.retain(|(name, _)| !positions.contains(name));
            if edit != VariableEdit::Remove {
                let insertion = if let Some((option, index)) = layout.location {
                    let location = select(arg(index)?)?;
                    let [anchor] = location.as_slice() else {
                        return Err(invalid_variable("expected one reference variable"));
                    };
                    let offset = usize::from(option == VariableOption::After);
                    if let Some(position) = order.iter().position(|(s, _)| s == anchor) {
                        position + offset
                    } else {
                        let original = indices[anchor.as_str()];
                        order
                            .iter()
                            .take_while(|(_, i)| i.is_some_and(|v| v < original))
                            .count()
                    }
                } else {
                    order.len()
                };
                let inserted = if edit == VariableEdit::Add {
                    let added = new_names
                        .unwrap_or_else(|| input_variable_names(1, layout.data, args.len() + 1));
                    if added.len() != layout.data {
                        return Err(invalid_variable(
                            "addvars: supply one name per new variable",
                        ));
                    }
                    for i in 0..layout.data {
                        if value_row_count(arg(i)?)? != height {
                            return Err(invalid_variable(
                                "addvars: variable height must match the table",
                            ));
                        }
                    }
                    added.into_iter().map(|s| (s, None)).collect::<Vec<_>>()
                } else {
                    selected
                        .iter()
                        .map(|s| (s.clone(), Some(indices[s.as_str()])))
                        .collect()
                };
                order.splice(insertion..insertion, inserted);
            }
        }
    }
    publish(
        runtime,
        table,
        order,
        (0..layout.data)
            .map(|i| arg(i).map(|v| (v, None)))
            .collect::<BuiltinResult<Vec<_>>>()?,
    )
}

pub(super) fn publish(
    runtime: Option<&RuntimeContext>,
    mut table: ObjectInstance,
    order: Vec<(String, Option<usize>)>,
    additions: Vec<(&Value, Option<usize>)>,
) -> BuiltinResult<Value> {
    let names = table_variable_names_from_object(&table)?;
    let props = table_public_properties(&table)?;
    let variables = table_variables_ref(&table)?;
    let height = table_height(&table)?;
    let output = order.iter().map(|(s, _)| s.clone()).collect::<Vec<_>>();
    if !output.is_empty() {
        validate_variable_names(&output)?;
    }
    if let Some(dims) = props.fields.get(DIMENSION_NAMES).and_then(TextList::read) {
        for dim in dims.texts()? {
            if output.contains(&dim) {
                return Err(invalid_variable(
                    "variable names must differ from dimension names",
                ));
            }
        }
    }
    let mut fields = Vec::with_capacity(order.len());
    let mut added = 0;
    for (name, index) in &order {
        let value = if let Some(i) = index {
            variables
                .ok_or_else(|| invalid_variable("missing variable storage"))?
                .fields
                .get(&names[*i])
                .ok_or_else(|| invalid_variable("missing variable storage"))?
        } else {
            let (v, _) = *additions
                .get(added)
                .ok_or_else(|| invalid_variable("missing replacement variable"))?;
            added += 1;
            v
        };
        fields.push((name.as_str(), value));
    }
    let columns = crate::execution::structure::construct_struct_from_fields_in_optional_context(
        runtime,
        fields.iter().copied(),
    )?;
    let mut origins = additions.iter();
    let sources = order
        .iter()
        .map(|(_, i)| i.or_else(|| origins.next().and_then(|(_, src)| *src)))
        .collect::<Vec<_>>();
    let metadata = |field| -> BuiltinResult<_> {
        let original = props.fields.get(field).and_then(TextList::read);
        let texts = sources
            .iter()
            .map(|i| match (&original, i) {
                (Some(list), Some(index)) if *index < list.len() => list.text(*index),
                _ => Ok(String::new()),
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        variable_metadata_cell(runtime, &texts)
    };
    let units = metadata(VARIABLE_UNITS)?;
    let descriptions = metadata(VARIABLE_DESCRIPTIONS)?;
    let labels = text_list_from_names(runtime, [1, output.len()], &output)?;
    let (props, _lease) = replace_struct_fields(
        runtime,
        &props,
        &[
            (VARIABLE_NAMES, labels.value().clone()),
            (VARIABLE_UNITS, units.value().clone()),
            (VARIABLE_DESCRIPTIONS, descriptions.value().clone()),
        ],
    )?;
    let mut updates = vec![
        (TABLE_VARIABLES_FIELD, columns.value().clone()),
        (TABLE_PROPERTIES_FIELD, Value::Struct(props.clone())),
        (PROPERTIES_MEMBER, Value::Struct(props)),
    ];
    if output.is_empty() && height > 0 {
        updates.push((TABLE_EMPTY_HEIGHT_FIELD, empty_height(height)?));
    }
    // The replacement validates the entire object before publication.
    let original = table.clone();
    remove_obsolete_height(runtime, &mut table, output.len(), height)?;
    replace_table_properties(runtime, &mut table, updates.iter().map(|(k, v)| (*k, v)))?;
    crate::builtins::table::object::custom::project(runtime, &original, &mut table, &sources)?;
    validate_tabular_geometry(&table)?;
    Ok(Value::Object(table))
}
