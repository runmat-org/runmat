//! One declaration supplies numerical entries and typed class method bindings.
use super::*;
use crate::*;
use runmat_types::StaticMethodName;
use runmat_types::{standard, ClassIdentity};

/// Both front ends classify an operand without reading an expression graph.
/// The runtime also validates the graph handle and the constant's storage.
pub enum OptimizationOperand<'a> {
    Unknown,
    RealNumeric,
    Object(&'a ClassIdentity),
    Unsupported,
}

impl OptimizationOperand<'_> {
    pub fn elementwise_function(
        self,
        entry: &BuiltinCatalogEntry,
        inputs: usize,
    ) -> Result<BuiltinCatalogIdentity, &'static str> {
        if !entry.descriptor.accepts_input_count(inputs) {
            return Err("expected one optimization operand");
        }
        let admitted = match self {
            Self::Unknown | Self::RealNumeric => true,
            Self::Object(class) => {
                class.is(standard::OPTIMIZATION_VARIABLE)
                    || class.is(standard::OPTIMIZATION_EXPRESSION)
            }
            Self::Unsupported => false,
        };
        if !admitted {
            return Err("expected an optimization variable, expression or real numeric constant");
        }
        let name = entry
            .identity
            .name
            .strip_prefix("optim.problemdef.OptimizationExpression.")
            .ok_or("expected an optimization expression method")?;
        Ok(BuiltinCatalogIdentity { name })
    }
}

const fn elementwise(
    name: &'static str,
    documentation: BuiltinDocumentation,
) -> BuiltinCatalogEntry {
    let mut entry = entry::entry(
        name,
        &descriptor::UNARY,
        documentation,
        inference::elementwise,
    );
    entry.contract.maturity = BuiltinContractMaturity::Complete;
    entry
}

const fn variadic(name: &'static str, documentation: BuiltinDocumentation) -> BuiltinCatalogEntry {
    entry::entry(
        name,
        &descriptor::VARIADIC,
        documentation,
        inference::expression,
    )
}

macro_rules! methods {
    ($(($entry:ident, $method:literal, $slug:literal, $form:ident)),* $(,)?) => {
        $(pub const $entry: BuiltinCatalogEntry = $form(
            concat!("optim.problemdef.OptimizationExpression.", $method),
            documentation::method(concat!("OptimizationExpression.", $method), $slug),
        );)*
        pub const OPTIMMODEL_NUMERICAL_METHODS: &[(StaticMethodName, &BuiltinCatalogEntry)] = &[
            $((StaticMethodName::new($method), &$entry)),*
        ];
    }
}
methods! {
    (OPTIMEXPR_SUM_CATALOG_ENTRY, "sum", "optimization-expression-sum", variadic),
    (OPTIMEXPR_MEAN_CATALOG_ENTRY, "mean", "optimization-expression-mean", variadic),
    (OPTIMEXPR_PROD_CATALOG_ENTRY, "prod", "optimization-expression-prod", variadic),
    (OPTIMEXPR_TRACE_CATALOG_ENTRY, "trace", "optimization-expression-trace", variadic),
    (OPTIMEXPR_CUMSUM_CATALOG_ENTRY, "cumsum", "optimization-expression-cumsum", variadic),
    (OPTIMEXPR_CUMPROD_CATALOG_ENTRY, "cumprod", "optimization-expression-cumprod", variadic),
    (OPTIMEXPR_DIFF_CATALOG_ENTRY, "diff", "optimization-expression-diff", variadic),
    (OPTIMEXPR_RESHAPE_CATALOG_ENTRY, "reshape", "optimization-expression-reshape", variadic),
    (OPTIMEXPR_DIAG_CATALOG_ENTRY, "diag", "optimization-expression-diag", variadic),
    (OPTIMEXPR_DOT_CATALOG_ENTRY, "dot", "optimization-expression-dot", variadic),
    (OPTIMEXPR_NORM_CATALOG_ENTRY, "norm", "optimization-expression-norm", variadic),
    (OPTIMEXPR_SQRT_CATALOG_ENTRY, "sqrt", "optimization-expression-sqrt", elementwise),
    (OPTIMEXPR_EXP_CATALOG_ENTRY, "exp", "optimization-expression-exp", elementwise),
    (OPTIMEXPR_LOG_CATALOG_ENTRY, "log", "optimization-expression-log", elementwise),
    (OPTIMEXPR_SIN_CATALOG_ENTRY, "sin", "optimization-expression-sin", elementwise),
    (OPTIMEXPR_COS_CATALOG_ENTRY, "cos", "optimization-expression-cos", elementwise),
    (OPTIMEXPR_TAN_CATALOG_ENTRY, "tan", "optimization-expression-tan", elementwise),
    (OPTIMEXPR_SEC_CATALOG_ENTRY, "sec", "optimization-expression-sec", elementwise),
    (OPTIMEXPR_CSC_CATALOG_ENTRY, "csc", "optimization-expression-csc", elementwise),
    (OPTIMEXPR_COT_CATALOG_ENTRY, "cot", "optimization-expression-cot", elementwise),
    (OPTIMEXPR_ASIN_CATALOG_ENTRY, "asin", "optimization-expression-asin", elementwise),
    (OPTIMEXPR_ACOS_CATALOG_ENTRY, "acos", "optimization-expression-acos", elementwise),
    (OPTIMEXPR_ATAN_CATALOG_ENTRY, "atan", "optimization-expression-atan", elementwise),
    (OPTIMEXPR_ASEC_CATALOG_ENTRY, "asec", "optimization-expression-asec", elementwise),
    (OPTIMEXPR_ACSC_CATALOG_ENTRY, "acsc", "optimization-expression-acsc", elementwise),
    (OPTIMEXPR_ACOT_CATALOG_ENTRY, "acot", "optimization-expression-acot", elementwise),
    (OPTIMEXPR_SINH_CATALOG_ENTRY, "sinh", "optimization-expression-sinh", elementwise),
    (OPTIMEXPR_COSH_CATALOG_ENTRY, "cosh", "optimization-expression-cosh", elementwise),
    (OPTIMEXPR_TANH_CATALOG_ENTRY, "tanh", "optimization-expression-tanh", elementwise),
    (OPTIMEXPR_SECH_CATALOG_ENTRY, "sech", "optimization-expression-sech", elementwise),
    (OPTIMEXPR_CSCH_CATALOG_ENTRY, "csch", "optimization-expression-csch", elementwise),
    (OPTIMEXPR_COTH_CATALOG_ENTRY, "coth", "optimization-expression-coth", elementwise),
    (OPTIMEXPR_ASINH_CATALOG_ENTRY, "asinh", "optimization-expression-asinh", elementwise),
    (OPTIMEXPR_ACOSH_CATALOG_ENTRY, "acosh", "optimization-expression-acosh", elementwise),
    (OPTIMEXPR_ATANH_CATALOG_ENTRY, "atanh", "optimization-expression-atanh", elementwise),
    (OPTIMEXPR_ASECH_CATALOG_ENTRY, "asech", "optimization-expression-asech", elementwise),
    (OPTIMEXPR_ACSCH_CATALOG_ENTRY, "acsch", "optimization-expression-acsch", elementwise),
    (OPTIMEXPR_ACOTH_CATALOG_ENTRY, "acoth", "optimization-expression-acoth", elementwise),
    (OPTIMEXPR_CAT_CATALOG_ENTRY, "cat", "optimization-expression-cat", variadic),
    (OPTIMEXPR_HORZCAT_CATALOG_ENTRY, "horzcat", "optimization-expression-horzcat", variadic),
    (OPTIMEXPR_VERTCAT_CATALOG_ENTRY, "vertcat", "optimization-expression-vertcat", variadic),
}
