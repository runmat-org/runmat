//! Tabular data import builtins.

mod cooperation;
pub(crate) mod import_options;
mod line_reader;
mod path;
mod write_owner;

pub mod csvread;
pub mod csvwrite;
pub mod dlmread;
pub mod dlmwrite;
pub mod readmatrix;
pub mod writecell;
pub mod writematrix;
pub mod xlsread;
pub mod xlswrite;

pub(crate) mod table_write;

#[cfg(test)]
fn infer_file_call(
    name: &str,
    args: &[runmat_value::Value],
    count: usize,
) -> (runmat_types::CallInference, bool) {
    use crate::value_fact::value_fact;
    use runmat_types::{
        CallRequest, InferenceSeverity, LiteralContext, LiteralValue, OutputSelection,
        RequestedOutputCount,
    };
    use runmat_value::Value;
    let entry = runmat_builtins::builtin_catalog_entry_by_name(name).unwrap();
    let request = CallRequest {
        arguments: args.iter().map(value_fact).collect(),
        literals: LiteralContext::new(
            args.iter()
                .map(|v| match v {
                    Value::Num(x) => LiteralValue::Number(*x),
                    Value::Bool(x) => LiteralValue::Bool(*x),
                    Value::String(s) => s.as_str().map_or(LiteralValue::Unknown, |s| {
                        LiteralValue::String(s.to_owned())
                    }),
                    _ => LiteralValue::Unknown,
                })
                .collect(),
        ),
        outputs: OutputSelection::new(RequestedOutputCount::Exactly(count)),
    };
    let inferred = runmat_builtins::infer_catalog_call(entry, &request);
    let rejected = inferred
        .diagnostics
        .iter()
        .any(|d| d.severity == InferenceSeverity::Error);
    (inferred, rejected)
}
