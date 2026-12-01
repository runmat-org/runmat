//! The `.drawing` value forms of sheet positions and scales.
//!
//! | Text | Model |
//! |---|---|
//! | `at = [100, 82.5] mm` | `[100, 82.5]`: millimetres on the sheet |
//! | `at = [4, 3.25] in` | `[101.6, 82.55]`: any length unit converts to millimetres |
//! | `scale = 1/2` | `[1, 2]`: one unit on the sheet per two of the model |
//!
//! Sheet coordinates always carry a unit. A bare `at = [100, 82.5]` is an error that shows the
//! written form, and so is the list form of a scale, `scale = [1, 2]`. The printer writes
//! millimetres with one trailing unit, and a scale as `<sheet>/<model>`.

use runmat_language::ast::Expr;
use runmat_language::document::EntryForms;
use runmat_language::json::{format_f64, Json, LowerError, ValueSyntax};
use runmat_language::lexical::FeaTokenKind;
use runmat_types::physical::{parse_unit_expression, DynamicDimension};

/// The field holding a sheet position.
const AT: &str = "at";
/// The field holding a sheet or view scale.
const SCALE: &str = "scale";

/// `inner`'s value forms, with the sheet position and scale forms of a drawing.
pub struct SheetValues<'a>(pub &'a dyn ValueSyntax);

impl ValueSyntax for SheetValues<'_> {
    fn lower(&self, expr: &Expr) -> Option<Result<Json, LowerError>> {
        self.0.lower(expr)
    }
    fn print(&self, value: &Json) -> Option<String> {
        self.0.print(value)
    }
    fn tag_field(&self, scope: Option<&str>, key: &str) -> Option<&'static str> {
        self.0.tag_field(scope, key)
    }
    fn wrapped_variant(&self, key: &str, variant: &str) -> bool {
        self.0.wrapped_variant(key, variant)
    }
    fn call_variant(&self, key: &str) -> bool {
        self.0.call_variant(key)
    }
    fn lower_keyed(&self, key: &str, expr: &Expr) -> Option<Result<Json, LowerError>> {
        match key {
            AT => Some(lower_position(expr)),
            SCALE => Some(lower_scale(expr)),
            _ => self.0.lower_keyed(key, expr),
        }
    }
    fn print_keyed(&self, key: &str, value: &Json) -> Option<String> {
        let own = match key {
            AT => print_position(value),
            SCALE => print_scale(value),
            _ => None,
        };
        own.or_else(|| self.0.print_keyed(key, value))
    }
    fn entry_forms(&self) -> Option<&dyn EntryForms> {
        self.0.entry_forms()
    }
    fn document_path(&self) -> Option<&str> {
        self.0.document_path()
    }
}

fn error(expr: &Expr, message: impl Into<String>) -> LowerError {
    LowerError::new(expr.span(), message).coded("cad.drawing.invalid")
}

/// Number text with its sign, from a number or a negated number.
fn signed_number(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Number(number) => Some(number.text()),
        Expr::Unary(unary) if unary.is_negative() => match unary.operand()? {
            Expr::Number(number) => Some(format!("-{}", number.text())),
            _ => None,
        },
        Expr::Group(group) => signed_number(&group.inner()?),
        _ => None,
    }
}

/// `text` × `scale` as a JSON number: an integer stays an integer when the scale is 1.
fn number(text: &str, scale: f64) -> Option<Json> {
    if scale == 1.0 && !text.contains(['.', 'e', 'E']) {
        if let Ok(whole) = text.parse::<i64>() {
            return Some(Json::Number(whole.into()));
        }
    }
    let value = text.parse::<f64>().ok()? * scale;
    serde_json::Number::from_f64(value).map(Json::Number)
}

/// `[x, y] <length unit>`, in millimetres.
fn lower_position(expr: &Expr) -> Result<Json, LowerError> {
    let written = "a sheet position carries its unit: `at = [100, 80] mm`";
    let Expr::Quantity(quantity) = expr else {
        return Err(error(expr, written));
    };
    let unit = quantity.unit();
    let scale = match parse_unit_expression(&unit) {
        Ok(definition) if DynamicDimension::from_unit(definition) == DynamicDimension::LENGTH => {
            // The unit's size in millimetres.
            definition.scale() * 1000.0
        }
        _ => {
            return Err(error(
                expr,
                format!("`{unit}` is not a length; a sheet position is in mm or in"),
            ))
        }
    };
    let Some(Expr::List(list)) = quantity.value() else {
        return Err(error(expr, written));
    };
    let items = list.items();
    if items.len() != 2 {
        return Err(error(expr, "a sheet position is `[x, y] mm`"));
    }
    items
        .iter()
        .map(|item| {
            signed_number(item)
                .and_then(|text| number(&text, scale))
                .ok_or_else(|| error(item, "a sheet position is two numbers: `[x, y] mm`"))
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Json::Array)
}

/// `<sheet>/<model>`, both whole numbers.
fn lower_scale(expr: &Expr) -> Result<Json, LowerError> {
    let written = "a scale is written `1/2`: one unit on the sheet per two of the model";
    let Expr::Binary(binary) = expr else {
        return Err(error(expr, written));
    };
    if binary.operator() != Some(FeaTokenKind::Slash) {
        return Err(error(expr, written));
    }
    let whole = |side: Option<Expr>| match side {
        Some(Expr::Number(number)) => number.text().parse::<u32>().ok(),
        _ => None,
    };
    match (whole(binary.lhs()), whole(binary.rhs())) {
        (Some(sheet), Some(model)) => Ok(Json::Array(vec![
            Json::Number(sheet.into()),
            Json::Number(model.into()),
        ])),
        _ => Err(error(expr, written)),
    }
}

fn print_position(value: &Json) -> Option<String> {
    let Json::Array(items) = value else {
        return None;
    };
    let [x, y] = items.as_slice() else {
        return None;
    };
    let mm = |v: &Json| match v {
        Json::Number(n) => n.as_f64().map(format_f64),
        _ => None,
    };
    Some(format!("[{}, {}] mm", mm(x)?, mm(y)?))
}

fn print_scale(value: &Json) -> Option<String> {
    let Json::Array(items) = value else {
        return None;
    };
    let [Json::Number(sheet), Json::Number(model)] = items.as_slice() else {
        return None;
    };
    Some(format!("{}/{}", sheet.as_u64()?, model.as_u64()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_language::json::print_json;

    #[test]
    fn positions_and_scales_print_their_written_forms() {
        let values = SheetValues(&super::super::value::CadValues);
        let at = Json::Array(vec![Json::Number(100.into()), Json::Number(82.into())]);
        assert_eq!(values.print_keyed(AT, &at).as_deref(), Some("[100, 82] mm"));
        let scale = Json::Array(vec![Json::Number(1.into()), Json::Number(2.into())]);
        assert_eq!(values.print_keyed(SCALE, &scale).as_deref(), Some("1/2"));
        // Other fields keep the inner forms.
        assert_eq!(print_json(&Json::Number(3.into()), &values, 0), "3");
    }
}
