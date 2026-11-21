//! Dispatches a numeric-limit request to its typed implementation family.

use runmat_value::Value;

use crate::context::RuntimeContext;
use crate::BuiltinResult;

use super::operation::LimitOperation;

pub(super) fn run(
    arguments: crate::call::BuiltinArguments,
    operation: LimitOperation,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<Value> {
    match operation {
        LimitOperation::Integer { name, kind } => super::integer::execute(arguments, kind, name),
        LimitOperation::Floating { name, kind } => {
            super::floating::execute(arguments, kind, name, runtime)
        }
    }
}
