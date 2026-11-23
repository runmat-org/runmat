//! Typed options for a regexpPattern expression; legacy Regex sources are unchanged.

use crate::BuiltinResult;
use regex_syntax::ast::{self, Ast, Visitor};
use runmat_value::{IntValue, Value};
use std::fmt::Write;

pub(super) const OPTIONS: &str = "RegexpOptions";
pub(super) const EXPRESSION: &str = "RegexpExpression";

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct RegexpOptions {
    pub dot_except_newline: bool,
    pub free_spacing: bool,
    pub ignore_case: bool,
    pub line_anchors: bool,
}

impl RegexpOptions {
    pub(super) fn to_value(self) -> Value {
        Value::Int(IntValue::U8(
            u8::from(self.dot_except_newline)
                | (u8::from(self.free_spacing) << 1)
                | (u8::from(self.ignore_case) << 2)
                | (u8::from(self.line_anchors) << 3),
        ))
    }

    pub(super) fn from_value(value: &Value) -> Option<Self> {
        let Value::Int(IntValue::U8(bits)) = value else {
            return None;
        };
        let bits = *bits;
        if bits & !0x0f != 0 {
            return None;
        }
        Some(Self {
            dot_except_newline: bits & 1 != 0,
            free_spacing: bits & 2 != 0,
            ignore_case: bits & 4 != 0,
            line_anchors: bits & 8 != 0,
        })
    }

    /// Parse under the authored dialect before embedding this operand. In
    /// particular, a trailing free-spacing comment cannot consume a wrapper
    /// delimiter or a later operand. The existing regex parser also owns
    /// inline option scoping, Unicode classes and capture syntax.
    pub(super) fn append<W: Write + ?Sized>(
        self,
        expression: &str,
        output: &mut W,
        builtin: &str,
        consumer_ignore_case: bool,
    ) -> BuiltinResult<()> {
        let invalid = |message: String| {
            crate::builtins::strings::core::compat::compat_error(
                builtin,
                format!("{builtin}: invalid pattern: {message}"),
            )
        };
        let ast = ast::parse::ParserBuilder::new()
            .ignore_whitespace(self.free_spacing)
            .build()
            .parse(expression)
            .map_err(|cause| invalid(cause.to_string()))?;
        ast::visit(&ast, AuthoredRepetitions).map_err(|cause| invalid(cause.to_owned()))?;
        let hir = regex_syntax::hir::translate::TranslatorBuilder::new()
            .dot_matches_new_line(!self.dot_except_newline)
            .case_insensitive(self.ignore_case || consumer_ignore_case)
            .multi_line(self.line_anchors)
            .build()
            .translate(expression, &ast)
            .map_err(|cause| invalid(cause.to_string()))?;
        // The normalized program's options are already lowered. Scope its
        // textual projection so unrelated operand flags cannot reinterpret it.
        write!(output, "(?-imsxU:{hir})")
            .map_err(|_| invalid("expression text exceeds its admitted length".to_owned()))
    }

    pub(super) fn finite_whole_dot_all(self) -> Option<bool> {
        if self.free_spacing || self.ignore_case {
            return None;
        }
        // The finite source recognizer accepts no unescaped anchors, so line
        // versus text anchoring cannot affect a recognized expression.
        Some(!self.dot_except_newline)
    }
}

struct AuthoredRepetitions;

impl Visitor for AuthoredRepetitions {
    type Output = ();
    type Err = &'static str;

    fn finish(self) -> Result<(), Self::Err> {
        Ok(())
    }

    fn visit_pre(&mut self, ast: &Ast) -> Result<(), Self::Err> {
        // The crate parses e.g. `a*+` as a Rust nested repetition. MATLAB
        // defines it as possessive. Never silently run the other expression.
        if matches!(ast, Ast::Repetition(rep) if matches!(rep.ast.as_ref(), Ast::Repetition(_))) {
            return Err("possessive or ungrouped repeated quantifiers are unsupported");
        }
        Ok(())
    }
}
