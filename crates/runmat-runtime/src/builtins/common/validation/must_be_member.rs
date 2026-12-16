//! Identity-owned mustBeMember admission and execution.
use super::{BuiltinResult, Value};
use runmat_builtins::{MUST_BE_MEMBER_CATALOG_ENTRY, MUST_BE_MEMBER_ERROR_OUTPUTS};
#[runmat_macros::runtime_builtin(
    name = "mustBeMember",
    binding_variant = "default",
    builtin_path = "crate::builtins::common::validation::must_be_member"
)]
async fn builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    evaluate(args).await
}
pub(super) async fn evaluate(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    super::admission::inputs(
        &MUST_BE_MEMBER_CATALOG_ENTRY,
        &MUST_BE_MEMBER_ERROR_OUTPUTS,
        args.view(),
    )?;
    use super::ValidationAtom::*;
    let Some(choices) = super::membership::member_failure(&args[0], &args[1]).await? else {
        return super::pass();
    };
    let mut message = String::from("Value must be a member of the supplied set.");
    if !choices.is_empty() {
        // Bound the diagnostic for large arrays without rounding wide integers.
        let mut listed = choices
            .iter()
            .take(32)
            .map(|item| match item {
                Text(name) => super::validate_string::quoted_choice(name),
                Integer(n) => n.to_i128().to_string(),
                Number(n) => n.to_string(),
                Bool(b) => b.to_string(),
                MissingString => "<missing>".into(),
                ComplexNumber(re, im) => format!("{re}{im:+}i"),
                ComplexInteger(re, im) => format!("{}{:+}i", re.to_i128(), im.to_i128()),
            })
            .collect::<Vec<_>>();
        if choices.len() > listed.len() {
            listed.push("…".into());
        }
        message = format!(
            "Value must be one of these values:\n\n{}.",
            listed.join(", ")
        );
    }
    Err(super::validation_error("mustBeMember", message))
}
