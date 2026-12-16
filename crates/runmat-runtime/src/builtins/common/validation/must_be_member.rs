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
    let mut message = String::from("be a member of the supplied set.");
    if !choices.is_empty() {
        // Limit diagnostic bytes, not the number of choices. Keep complete
        // quoted labels and exact wide integers up to the limit.
        const MAX_LIST_BYTES: usize = 64 * 1024;
        let mut listed = String::new();
        for item in &choices {
            let choice = match item {
                Text(name) => super::validate_string::quoted_choice(name),
                Integer(n) => n.to_i128().to_string(),
                Number(n) => n.to_string(),
                Bool(b) => b.to_string(),
                MissingString => "<missing>".into(),
                ComplexNumber(re, im) => format!("{re}{im:+}i"),
                ComplexInteger(re, im) => format!("{}{:+}i", re.to_i128(), im.to_i128()),
            };
            if !listed.is_empty() {
                listed.push_str(", ");
            }
            if listed.len() + choice.len() > MAX_LIST_BYTES {
                listed.push('…');
                break;
            }
            listed.push_str(&choice);
        }
        message = format!("be one of these values:\n\n{listed}.");
    }
    Err(super::errors::constraint_error("mustBeMember", message))
}
