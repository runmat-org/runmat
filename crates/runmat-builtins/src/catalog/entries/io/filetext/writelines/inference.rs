use crate::{
    catalog::entries::io::text_admission::{finish, input, reject, Role},
    BuiltinCatalogEntry,
};
use runmat_types::*;
pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() < 2 || !request.arguments.len().saturating_sub(2).is_multiple_of(2) {
        reject(
            &mut diagnostics,
            0,
            "expected required inputs and paired supported text options",
        );
    }
    input(request, 0, Role::Lines, &mut diagnostics);
    input(request, 1, Role::Scalar, &mut diagnostics);
    let mut seen = std::collections::HashSet::new();
    for index in (2..request.arguments.len()).step_by(2) {
        input(request, index, Role::Scalar, &mut diagnostics);
        input(request, index + 1, Role::Scalar, &mut diagnostics);
        if let Some(option) = request.literals.literal_string_at(index) {
            if !seen.insert(option.clone()) {
                reject(&mut diagnostics, index, "duplicate option");
            }
            let value = request.literals.literal_string_at(index + 1);
            let valid = match option.as_str() {
                "lineending" => value.is_none_or(|v| {
                    matches!(
                        v.as_str(),
                        "unix"
                            | "lf"
                            | "windows"
                            | "pc"
                            | "crlf"
                            | "mac"
                            | "cr"
                            | "\n"
                            | "\r"
                            | "\r\n"
                            | "\\n"
                            | "\\r"
                            | "\\r\\n"
                    )
                }),
                "writemode" => value.is_none_or(|v| matches!(v.as_str(), "overwrite" | "append")),
                "encoding" => true,
                _ => {
                    reject(&mut diagnostics, index, "unsupported option");
                    continue;
                }
            };
            if !valid {
                reject(&mut diagnostics, index + 1, "unsupported option value");
            }
        }
    }
    let output = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Double,
        domain: NumericDomain::Real,
    }));
    finish(request, entry, output, diagnostics)
}
