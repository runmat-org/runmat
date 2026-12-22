//! Conservative static facts for the ordinary matrix-solve and norm family.
//! Actual numerical options, provider precision, and singularity remain the
//! Runtime algorithm's authority; facts are emitted only when route-invariant.

use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::BuiltinCatalogEntry;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, LiteralValue, NumericClass, NumericDomain,
    NumericFact, ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

fn input(request: &CallRequest) -> ValueFact {
    request
        .arguments
        .first()
        .cloned()
        .unwrap_or_else(|| ValueFact::unknown(DynamicReason::RuntimeValue))
}

fn dimensions(input: &ValueFact) -> Option<(Option<usize>, Option<usize>)> {
    if input.is_scalar() {
        return Some((Some(1), Some(1)));
    }
    let dims = input.shape.known_dims()?;
    if dims.len() < 2 || dims.iter().skip(2).any(|dim| *dim != Some(1)) {
        return None;
    }
    Some((dims[0], dims[1]))
}

fn shape(rows: Option<usize>, columns: Option<usize>) -> ShapeFact {
    ShapeFact::from(vec![rows, columns])
}

fn output(input: &ValueFact, shape: ShapeFact, real: bool, double: bool) -> ValueFact {
    let mut result = ValueFact::unknown(DynamicReason::RuntimeValue);
    result.storage = if shape.element_count() == Some(1) {
        StorageFact::Unknown
    } else {
        StorageFact::Dense
    };
    result.shape = shape;
    result.residency = if input.residency == ResidencyFact::Host {
        ResidencyFact::Host
    } else {
        ResidencyFact::Unknown
    };
    // Provider hooks and owning-provider upload may choose their physical
    // floating precision. Only a proved host route can carry a class fact.
    if input.residency == ResidencyFact::Host {
        let numeric = match &input.kind {
            ValueKindFact::Numeric(numeric) => Some(*numeric),
            ValueKindFact::Logical => Some(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            }),
            _ => None,
        };
        if let Some(numeric) = numeric {
            result.kind = ValueKindFact::Numeric(NumericFact {
                class: if !double && numeric.class == NumericClass::Single {
                    NumericClass::Single
                } else {
                    NumericClass::Double
                },
                domain: if real {
                    NumericDomain::Real
                } else {
                    numeric.domain
                },
            });
        }
    }
    result
}

fn scalar(input: &ValueFact, double: bool, real: bool) -> ValueFact {
    let mut result = output(input, ShapeFact::Scalar, real, double);
    // A host Single scalar is physically a 1x1 Tensor in several members;
    // do not infer scalar storage from scalar geometry.
    result.storage = StorageFact::Unknown;
    result
}

fn diagnostics(
    request: &CallRequest,
    max_args: usize,
    code: &'static str,
) -> Vec<runmat_types::InferenceDiagnostic> {
    let mut diagnostics = Vec::new();
    if request.arguments.is_empty() {
        diagnostics.push(argument_error(code, "matrix input is required", 0));
    } else if request.arguments.len() > max_args {
        diagnostics.push(argument_error(code, "too many arguments", max_args));
    }
    diagnostics
}

macro_rules! scalar_inference {
    ($name:ident, $max:expr, $code:expr, $double:expr, $real:expr) => {
        pub(super) fn $name(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
            let matrix = input(request);
            finish_fixed_outputs(
                entry,
                request,
                vec![scalar(&matrix, $double, $real)],
                diagnostics(request, $max, $code),
            )
        }
    };
}

scalar_inference!(
    infer_cond,
    2,
    super::COND_ERROR_INVALID_ARGUMENT.code,
    false,
    true
);
scalar_inference!(
    infer_det,
    1,
    super::DET_ERROR_INVALID_INPUT.code,
    false,
    false
);
scalar_inference!(
    infer_norm,
    2,
    super::NORM_ERROR_INVALID_ARGUMENT.code,
    false,
    true
);
scalar_inference!(
    infer_rank,
    2,
    super::RANK_ERROR_INVALID_ARGUMENT.code,
    true,
    true
);
scalar_inference!(
    infer_rcond,
    1,
    super::RCOND_ERROR_INVALID_INPUT.code,
    false,
    true
);

pub(super) fn infer_inv(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let matrix = input(request);
    finish_fixed_outputs(
        entry,
        request,
        vec![output(&matrix, matrix.shape.clone(), false, false)],
        diagnostics(request, 1, super::INV_ERROR_INVALID_INPUT.code),
    )
}

pub(super) fn infer_linsolve(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let lhs = input(request);
    let rhs = request.arguments.get(1);
    let rows = dimensions(&lhs).map(|(_, cols)| cols).unwrap_or(None);
    let columns = rhs
        .and_then(dimensions)
        .map(|(_, cols)| cols)
        .unwrap_or(None);
    let mut solution = output(&lhs, shape(rows, columns), false, false);
    if lhs.residency == ResidencyFact::Host
        && rhs.is_some_and(|value| value.residency == ResidencyFact::Host)
    {
        solution.kind = match (lhs.numeric(), rhs.and_then(ValueFact::numeric)) {
            (Some(left), Some(right)) => ValueKindFact::Numeric(NumericFact {
                class: if left.class == NumericClass::Single && right.class == NumericClass::Single
                {
                    NumericClass::Single
                } else {
                    NumericClass::Double
                },
                domain: if left.domain == NumericDomain::Complex
                    || right.domain == NumericDomain::Complex
                {
                    NumericDomain::Complex
                } else {
                    NumericDomain::Real
                },
            }),
            _ => ValueKindFact::Unknown,
        };
    } else {
        solution.kind = ValueKindFact::Unknown;
        solution.residency = ResidencyFact::Unknown;
    }
    if entry.identity.name == "lsqminnorm" {
        let mut errors = diagnostics(request, 6, "RM.LSQMINNORM.INVALID_INPUT");
        if rhs.is_none() {
            errors.push(argument_error(
                "RM.LSQMINNORM.INVALID_INPUT",
                "right-hand side is required",
                1,
            ));
        }
        if let (Some((Some(m), _)), Some((Some(k), _))) =
            (dimensions(&lhs), rhs.and_then(dimensions))
        {
            if m != k {
                errors.push(argument_error(
                    "RM.LSQMINNORM.INVALID_INPUT",
                    "row counts must agree",
                    1,
                ));
            }
        }
        if let ValueKindFact::Numeric(out) = &mut solution.kind {
            if lhs
                .numeric()
                .is_some_and(|v| v.class == NumericClass::Single)
                || rhs
                    .and_then(ValueFact::numeric)
                    .is_some_and(|v| v.class == NumericClass::Single)
            {
                out.class = NumericClass::Single;
            }
        }
        solution.storage = StorageFact::Dense;
        solution.residency = ResidencyFact::Host;
        return finish_fixed_outputs(entry, request, vec![solution], errors);
    }
    let mut condition = scalar(&lhs, true, true);
    if rhs.is_none_or(|value| value.residency != ResidencyFact::Host) {
        condition.kind = ValueKindFact::Unknown;
        condition.residency = ResidencyFact::Unknown;
    }
    finish_fixed_outputs(
        entry,
        request,
        vec![solution, condition],
        diagnostics(request, 3, super::LINSOLVE_ERROR_INVALID_ARGUMENT.code),
    )
}

pub(super) fn infer_null(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let matrix = input(request);
    let rows = dimensions(&matrix)
        .map(|(_, columns)| columns)
        .unwrap_or(None);
    let mut basis = output(&matrix, shape(rows, None), false, false);
    if request.arguments.len() > 1 {
        // Rational basis selection and a dynamic tolerance have different
        // publication paths; neither proves the original floating class.
        basis.kind = ValueKindFact::Unknown;
    }
    finish_fixed_outputs(
        entry,
        request,
        vec![basis],
        diagnostics(request, 2, super::NULL_ERROR_INVALID_ARGUMENT.code),
    )
}

pub(super) fn infer_pinv(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let matrix = input(request);
    let output_shape = dimensions(&matrix)
        .map(|(rows, columns)| shape(columns, rows))
        .unwrap_or(ShapeFact::Ranked { rank: 2 });
    finish_fixed_outputs(
        entry,
        request,
        vec![output(&matrix, output_shape, false, false)],
        diagnostics(request, 2, super::PINV_ERROR_INVALID_ARGUMENT.code),
    )
}

pub(super) fn infer_rref(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let matrix = input(request);
    let pivots = output(&matrix, shape(Some(1), None), true, true);
    finish_fixed_outputs(
        entry,
        request,
        vec![output(&matrix, matrix.shape.clone(), false, true), pivots],
        diagnostics(request, 2, super::RREF_ERROR_INVALID_ARGUMENT.code),
    )
}

pub(super) fn infer_vecnorm(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let matrix = input(request);
    let output_shape = vecnorm_shape(request, &matrix);
    finish_fixed_outputs(
        entry,
        request,
        vec![output(&matrix, output_shape, true, false)],
        diagnostics(request, 3, super::VECNORM_ERROR_INVALID_ARGUMENT.code),
    )
}

fn vecnorm_shape(request: &CallRequest, input: &ValueFact) -> ShapeFact {
    let Some(mut dimensions) = input.shape.known_dims() else {
        return ShapeFact::Unknown;
    };
    let axis = if request.arguments.len() >= 3 {
        let Some(index) = request
            .literals
            .literal_args
            .get(2)
            .and_then(positive_dimension)
        else {
            return ShapeFact::Ranked {
                rank: dimensions.len(),
            };
        };
        index - 1
    } else {
        let Some(index) = dimensions.iter().position(|dim| *dim != Some(1)) else {
            return input.shape.clone();
        };
        if dimensions[index].is_none() {
            return ShapeFact::Ranked {
                rank: dimensions.len(),
            };
        }
        index
    };
    if axis < dimensions.len() {
        dimensions[axis] = Some(1);
    }
    ShapeFact::from(dimensions)
}

fn positive_dimension(literal: &LiteralValue) -> Option<usize> {
    match literal {
        LiteralValue::Integer { .. } => usize::try_from(literal.integer_value_i128()?)
            .ok()
            .filter(|n| *n > 0),
        LiteralValue::Number(value)
            if value.is_finite() && *value > 0.0 && value.fract() == 0.0 =>
        {
            let integer = *value as u128;
            usize::try_from(integer)
                .ok()
                .filter(|n| *n > 0 && *n as f64 == *value)
        }
        _ => None,
    }
}

pub(super) fn infer_matrix_function(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let a = input(request);
    let basis = entry.identity.name == "orth";
    let dims = if basis {
        shape(dimensions(&a).and_then(|d| d.0), None)
    } else {
        a.shape.clone()
    };
    let mut result = output(&a, dims, false, false);
    if matches!(entry.identity.name, "sqrtm" | "logm") {
        result.kind = ValueKindFact::Unknown;
    }
    let mut errors = diagnostics(
        request,
        if basis { 2 } else { 1 },
        entry.descriptor.errors[0].code,
    );
    if !basis && matches!(dimensions(&a),Some((Some(m),Some(n))) if m!=n) {
        errors.push(argument_error(
            entry.descriptor.errors[0].code,
            "Expected a square matrix",
            0,
        ));
    }
    finish_fixed_outputs(entry, request, vec![result], errors)
}

pub(super) fn infer_pages(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let a = input(request);
    let inverse = entry.identity.name == "pageinv";
    let code = entry.descriptor.errors[0].code;
    let mut errors = diagnostics(request, if inverse { 1 } else { 3 }, code);
    let mut dims = a.shape.known_dims().filter(|v| v.len() >= 2);
    if inverse {
        if matches!(&dims,Some(d) if d[0].is_some() && d[1].is_some() && d[0]!=d[1]) {
            errors.push(argument_error(code, "Expected square pages", 0));
        }
    } else if request.arguments.len() < 2 {
        errors.push(argument_error(code, "Right hand side is required", 0));
        dims = None;
    } else {
        if request.arguments.len() == 3 {
            match request
                .literals
                .literal_string_at(1)
                .map(|s| s.to_ascii_lowercase())
                .as_deref()
            {
                Some("none") => {}
                Some("transpose" | "ctranspose") => {
                    if let Some(d) = &mut dims {
                        d.swap(0, 1);
                    }
                }
                Some(_) => errors.push(argument_error(code, "Invalid page transpose", 1)),
                None => dims = None,
            }
        }
        dims = dims
            .zip(
                request
                    .arguments
                    .last()
                    .and_then(|v| v.shape.known_dims())
                    .filter(|v| v.len() >= 2),
            )
            .map(|(lhs, rhs)| {
                let arg = request.arguments.len() - 1;
                if lhs[0].is_some() && rhs[0].is_some() && lhs[0] != rhs[0] {
                    errors.push(argument_error(code, "Page row counts must agree", arg));
                }
                let mut out = vec![lhs[1], rhs[1]];
                for k in 2..lhs.len().max(rhs.len()) {
                    out.push(
                        match (
                            lhs.get(k).copied().unwrap_or(Some(1)),
                            rhs.get(k).copied().unwrap_or(Some(1)),
                        ) {
                            (Some(1), x) | (x, Some(1)) => x,
                            (Some(x), Some(y)) if x != y => {
                                errors.push(argument_error(
                                    code,
                                    "Incompatible page dimensions",
                                    arg,
                                ));
                                None
                            }
                            (x, y) => x.or(y),
                        },
                    );
                }
                out
            });
    }
    let mut solution = output(
        &a,
        dims.clone().map_or(ShapeFact::Unknown, ShapeFact::from),
        false,
        false,
    );
    if !inverse {
        solution.kind = ValueKindFact::Unknown;
    }
    let rc = output(
        &a,
        dims.map_or(ShapeFact::Unknown, |mut d| {
            d[0] = Some(1);
            d[1] = Some(1);
            ShapeFact::from(d)
        }),
        true,
        false,
    );
    finish_fixed_outputs(entry, request, vec![solution, rc], errors)
}

pub(super) fn infer_normest(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let matrix = input(request);
    finish_fixed_outputs(
        entry,
        request,
        vec![scalar(&matrix, false, true), scalar(&matrix, true, true)],
        diagnostics(request, 2, entry.descriptor.errors[0].code),
    )
}

pub(super) fn infer_balance(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let a = input(request);
    let mut errors = diagnostics(request, 2, "RM.BALANCE.INVALID_INPUT");
    if let Some((Some(m), Some(n))) = dimensions(&a) {
        if m != n {
            errors.push(argument_error(
                "RM.BALANCE.INVALID_INPUT",
                "expected square matrix",
                0,
            ));
        }
    }
    let mut b = output(&a, a.shape.clone(), false, false);
    b.storage = StorageFact::Dense;
    b.residency = ResidencyFact::Host;
    let column = shape(dimensions(&a).and_then(|d| d.0), Some(1));
    let out = match request.outputs.requested.known_count() {
        Some(0 | 1) => vec![b],
        Some(2) => vec![output(&a, a.shape.clone(), true, false), b],
        Some(_) => vec![
            output(&a, column.clone(), true, false),
            output(&a, column, true, true),
            b,
        ],
        None => vec![
            ValueFact::unknown(DynamicReason::RuntimeValue),
            ValueFact::unknown(DynamicReason::RuntimeValue),
            b,
        ],
    };
    finish_fixed_outputs(entry, request, out, errors)
}

pub(super) fn infer_condest(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let a = input(request);
    let mut errors = diagnostics(request, 2, "RM.CONDEST.INVALID_INPUT");
    if let Some((Some(m), Some(n))) = dimensions(&a) {
        if m != n {
            errors.push(argument_error(
                "RM.CONDEST.INVALID_INPUT",
                "expected square matrix",
                0,
            ));
        }
    }
    let mut witness = output(
        &a,
        shape(dimensions(&a).and_then(|d| d.0), Some(1)),
        false,
        false,
    );
    witness.storage = StorageFact::Dense;
    witness.residency = ResidencyFact::Host;
    finish_fixed_outputs(
        entry,
        request,
        vec![scalar(&a, true, false), witness],
        errors,
    )
}

pub(super) fn infer_lsqr(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let a = input(request);
    let mut errors = diagnostics(request, 7, "RM.LSQR.INVALID_INPUT");
    if request.arguments.len() < 2 {
        errors.push(argument_error(
            "RM.LSQR.INVALID_INPUT",
            "expected a right-hand side",
            1,
        ));
    }
    let column = |n| {
        let mut v = ValueFact::unknown(DynamicReason::RuntimeValue);
        v.shape = shape(n, Some(1));
        v.storage = StorageFact::Dense;
        v.residency = ResidencyFact::Host;
        v
    };
    let x = column(a.numeric().and_then(|_| dimensions(&a)?.1));
    let flag = scalar(&a, true, true);
    finish_fixed_outputs(
        entry,
        request,
        vec![
            x,
            flag.clone(),
            flag.clone(),
            flag,
            column(None),
            column(None),
        ],
        errors,
    )
}
