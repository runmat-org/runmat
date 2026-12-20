//! Translate physical Parquet names only when publishing the tabular result.
use super::*;
use crate::builtins::common::identifiers::{is_valid_varname, MATLAB_NAME_LENGTH_MAX};
use runmat_builtins::ParquetVariableNamingRule;
use std::collections::HashMap;

pub(super) fn project<'a>(
    schema_names: impl Iterator<Item = &'a str>,
    selected: &[String],
    rule: ParquetVariableNamingRule,
) -> BuiltinResult<Vec<String>> {
    let schema = schema_names.collect::<Vec<_>>();
    let mut unique = HashSet::with_capacity(schema.len());
    for &name in &schema {
        if !unique.insert(name) {
            return Err(invalid_variable(format!(
                "parquetread: duplicate physical column name '{name}'"
            )));
        }
    }
    if rule == ParquetVariableNamingRule::Preserve {
        // Preserve text literally, subject to the table object's name domain.
        if !selected.is_empty() {
            validate_variable_names(selected)?;
        }
        return Ok(selected.to_vec());
    }

    let valid = |name: &str| is_valid_varname(name) && !is_reserved_table_name(name);
    // Reserve the valid source names before repairing any invalid ones.
    // Collisions and fallback ordinals depend on file order, never projection.
    let mut used = schema
        .iter()
        .copied()
        .filter(|name| valid(name))
        .map(str::to_owned)
        .collect::<HashSet<_>>();
    let mut repaired = HashMap::new();
    let mut suffixes = HashMap::<String, usize>::new();
    for (ordinal, &source) in schema.iter().enumerate() {
        if valid(source) {
            continue;
        }
        let mut base = make_valid_variable_name(source, ordinal + 1);
        // Table sanitization emits only ASCII. Keep room for a prefix or a
        // uniqueness suffix without exceeding the shared identifier limit.
        base.truncate(MATLAB_NAME_LENGTH_MAX);
        if !valid(&base) {
            base.truncate(MATLAB_NAME_LENGTH_MAX - 2);
            base.insert_str(0, "x_");
        }
        let candidate = if used.insert(base.clone()) {
            base
        } else {
            let suffix = suffixes.entry(base.clone()).or_insert(1);
            loop {
                *suffix = suffix
                    .checked_add(1)
                    .ok_or_else(|| invalid_variable("parquetread: column name suffix overflow"))?;
                let ending = format!("_{suffix}");
                let prefix = base.len().min(MATLAB_NAME_LENGTH_MAX - ending.len());
                let candidate = format!("{}{ending}", &base[..prefix]);
                if used.insert(candidate.clone()) {
                    break candidate;
                }
            }
        };
        repaired.insert(source, candidate);
    }
    Ok(selected
        .iter()
        .map(|name| {
            repaired
                .get(name.as_str())
                .cloned()
                .unwrap_or_else(|| name.clone())
        })
        .collect())
}

#[cfg(test)]
mod tests;
