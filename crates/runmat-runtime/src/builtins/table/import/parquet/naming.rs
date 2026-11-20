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
mod tests {
    use super::*;

    #[test]
    fn modified_names_are_valid_and_fixed_by_physical_schema_order() {
        let long = "a".repeat(MATLAB_NAME_LENGTH_MAX);
        let long_invalid = format!("{long} one");
        let schema = [
            "a b",
            "a_b",
            "for",
            "keep_",
            "Properties",
            &long_invalid,
            &long,
        ];
        let choose = |selection: &[&str]| {
            project(
                schema.iter().copied(),
                &selection
                    .iter()
                    .map(|name| (*name).to_owned())
                    .collect::<Vec<_>>(),
                ParquetVariableNamingRule::Modify,
            )
            .unwrap()
        };
        assert_eq!(
            choose(&["Properties", "a_b", "a b", "keep_", "for"]),
            ["x_Properties", "a_b", "a_b_2", "keep_", "x_for"],
        );
        assert_eq!(choose(&["a b"]), ["a_b_2"]);
        let long_selection = choose(&[&long_invalid, &long]);
        assert!(long_selection.iter().all(|name| is_valid_varname(name)));
        assert!(long_selection[0].ends_with("_2"));
        assert_eq!(long_selection[1], long);
        assert!(project(
            ["dup", "dup"].into_iter(),
            &["dup".to_owned()],
            ParquetVariableNamingRule::Preserve,
        )
        .is_err());
    }
}
