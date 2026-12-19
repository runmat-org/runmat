use super::*;

pub(super) fn generated_variable_names(count: usize) -> Vec<String> {
    (1..=count).map(|idx| format!("Var{idx}")).collect()
}

/// MATLAB names each data variable after the workspace variable passed for
/// it, and gives any other expression VarN, where N is the variable's
/// position. The active call site must have `total_arguments` arguments, so
/// a constructor that another builtin calls internally keeps VarN names.
pub(super) fn input_variable_names(
    first_argument: usize,
    count: usize,
    total_arguments: usize,
) -> Vec<String> {
    (0..count)
        .map(|index| {
            input_argument_name(first_argument + index, total_arguments)
                .unwrap_or_else(|| format!("Var{}", index + 1))
        })
        .collect()
}

/// The workspace variable name of argument `index` when the call site passed a
/// plain variable there (the `inputname` rule), otherwise `None`.
pub(super) fn input_argument_name(index: usize, total_arguments: usize) -> Option<String> {
    let from_callsite = crate::callsite::current_callsite()
        .is_some_and(|callsite| callsite.arg_spans.len() == total_arguments);
    from_callsite
        .then(|| crate::callsite::arg_text(index))
        .flatten()
        .map(|text| text.trim().to_string())
        .filter(|text| {
            let mut chars = text.chars();
            chars
                .next()
                .is_some_and(|first| first.is_ascii_alphabetic())
                && chars.all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
        })
}

pub(super) fn make_unique_variable_names(names: Vec<String>) -> Vec<String> {
    make_unique_names(
        names
            .into_iter()
            .enumerate()
            .map(|(idx, name)| make_valid_variable_name(&name, idx + 1))
            .collect(),
    )
}

pub(super) fn validate_variable_names(names: &[String]) -> BuiltinResult<()> {
    if names.is_empty() {
        return Err(invalid_variable("table: variable names must not be empty"));
    }
    let mut used = HashSet::new();
    for name in names {
        if name.is_empty() {
            return Err(invalid_variable("table: variable names must not be blank"));
        }
        if is_reserved_table_name(name) {
            return Err(invalid_variable(format!(
                "table: reserved variable name '{name}'"
            )));
        }
        if !used.insert(name.as_str()) {
            return Err(crate::runtime_error::matlab_error(
                invalid_variable(format!("table: duplicate variable name '{name}'")),
                "table:DuplicateVarNames",
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_array2table_names(
    variable_names: &[String],
    row_names: &mut Option<Vec<String>>,
    dimension_names: Option<&[String]>,
) -> BuiltinResult<()> {
    validate_tabular_conversion_names(
        "array2table",
        variable_names,
        row_names,
        dimension_names,
        DEFAULT_ROW_DIM_NAME,
    )
}

pub(super) fn validate_timetable_names(
    context: &str,
    variable_names: &[String],
    dimension_names: Option<&[String]>,
) -> BuiltinResult<()> {
    let mut no_row_names = None;
    validate_tabular_conversion_names(
        context,
        variable_names,
        &mut no_row_names,
        dimension_names,
        "Time",
    )
}

fn validate_tabular_conversion_names(
    context: &str,
    variable_names: &[String],
    row_names: &mut Option<Vec<String>>,
    dimension_names: Option<&[String]>,
    default_row_dimension_name: &str,
) -> BuiltinResult<()> {
    let default_dimension_names = [
        default_row_dimension_name.to_string(),
        DEFAULT_VARIABLE_DIM_NAME.to_string(),
    ];
    let effective_dimension_names = dimension_names.unwrap_or(&default_dimension_names);
    if effective_dimension_names.len() != 2 {
        return Err(invalid_variable(format!(
            "{context}: DimensionNames must contain exactly two names"
        )));
    }
    validate_nonempty_distinct_names(context, effective_dimension_names, "dimension")?;
    for name in effective_dimension_names {
        if is_reserved_table_name(name) {
            return Err(invalid_variable(format!(
                "{context}: reserved dimension name '{name}'"
            )));
        }
    }

    validate_nonempty_distinct_names(context, variable_names, "variable")?;
    for name in variable_names {
        if is_reserved_table_name(name)
            || effective_dimension_names
                .iter()
                .any(|dimension_name| dimension_name == name)
        {
            return Err(invalid_variable(format!(
                "{context}: reserved variable name '{name}'"
            )));
        }
    }

    if let Some(names) = row_names {
        for name in names.iter_mut() {
            *name = name.trim().to_string();
        }
        validate_nonempty_distinct_names(context, names, "row")?;
        if let Some(name) = names.iter().find(|name| name.contains(':')) {
            return Err(invalid_variable(format!(
                "{context}: row name '{name}' must not contain a colon"
            )));
        }
    }
    Ok(())
}

fn validate_nonempty_distinct_names(
    context: &str,
    names: &[String],
    kind: &str,
) -> BuiltinResult<()> {
    let mut used = HashSet::new();
    for name in names {
        if name.is_empty() {
            return Err(invalid_variable(format!(
                "{context}: {kind} names must not be empty"
            )));
        }
        if !used.insert(name.as_str()) {
            return Err(invalid_variable(format!(
                "{context}: duplicate {kind} name '{name}'"
            )));
        }
    }
    Ok(())
}

pub(super) fn is_reserved_table_name(name: &str) -> bool {
    matches!(
        name,
        PROPERTIES_MEMBER | VARIABLE_NAMES | ROW_NAMES | DIMENSION_NAMES | ":"
    )
}

pub(super) fn validate_unique_names(names: &[String]) -> BuiltinResult<()> {
    let mut used = HashSet::new();
    for name in names {
        if !used.insert(name.as_str()) {
            return Err(crate::runtime_error::matlab_error(
                invalid_variable(format!("table: duplicate variable name '{name}'")),
                "table:DuplicateVarNames",
            ));
        }
    }
    Ok(())
}

pub(super) fn make_unique_names(names: Vec<String>) -> Vec<String> {
    let mut used = HashSet::new();
    let mut out = Vec::with_capacity(names.len());
    for (idx, name) in names.into_iter().enumerate() {
        let base = if name.is_empty() {
            format!("Var{}", idx + 1)
        } else {
            name
        };
        let mut candidate = base.clone();
        let mut suffix = 1usize;
        while used.contains(&candidate) {
            suffix += 1;
            candidate = format!("{base}_{suffix}");
        }
        used.insert(candidate.clone());
        out.push(candidate);
    }
    out
}

/// Use the same base, _2, _3 sequence for an admitted appended key. Existing
/// names remain borrowed; candidate text uses the canonical exact text owner.
pub(super) fn unique_appended_name_owned(
    runtime: &crate::context::RuntimeContext,
    base: &str,
    used: impl Fn(&str) -> bool,
) -> BuiltinResult<runmat_value::Utf8Text> {
    let mut candidate = crate::call::argument_text::copy_str(base, Some(runtime))?;
    let mut suffix = 1u64;
    while used(candidate.as_str()) {
        suffix = suffix
            .checked_add(1)
            .ok_or_else(|| invalid_variable("table: variable suffix overflow"))?;
        let digits = crate::call::argument_text::convert(
            &Value::Int(runmat_value::IntValue::U64(suffix)),
            Some(runtime),
        )?;
        candidate =
            crate::call::argument_text::copy_parts(&[base, "_", digits.as_str()], Some(runtime))?;
    }
    Ok(candidate)
}

pub(super) fn make_valid_variable_name(raw: &str, fallback_index: usize) -> String {
    let mut out = String::new();
    for (idx, ch) in raw.trim().chars().enumerate() {
        if (idx == 0 && (ch.is_ascii_alphabetic() || ch == '_'))
            || (idx > 0 && (ch.is_ascii_alphanumeric() || ch == '_'))
        {
            out.push(ch);
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    if out.is_empty() || !out.chars().next().unwrap().is_ascii_alphabetic() {
        format!("Var{fallback_index}")
    } else {
        out
    }
}
