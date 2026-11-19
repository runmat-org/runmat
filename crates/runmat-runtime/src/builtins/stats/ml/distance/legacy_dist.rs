//! Legacy neural-network weight geometry over dense host double matrices.

mod output;
#[cfg(test)]
mod tests;

use crate::builtins::common::shape::effective_rank;
use crate::builtins::stats::ml::pairwise_metric::try_scaled_lp_from_differences;
use crate::call::FunctionArgumentView;
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_builtins::{DistControl, DIST_INVALID_INPUT, DIST_UNSUPPORTED_FORM};
use runmat_value::Value;

pub(super) fn evaluate(
    runtime: Option<&RuntimeContext>,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    let first = args
        .get(0)
        .ok_or_else(|| invalid("expected positions, weights and inputs, or a command"))?;
    if let Value::CharArray(command) = first {
        if command.rows != 1
            || effective_rank(command.shape()) != 2
            || command.validate_layout().is_err()
        {
            return Err(invalid("expected a row character vector for the command"));
        }
        let control = DistControl::ALL.into_iter().find(|control| {
            command.cols == control.keyword().len()
                && command
                    .data()
                    .iter()
                    .map(|unit| unit.raw())
                    .eq(control.keyword().bytes().map(u16::from))
        });
        return match (control, args.len(), args.get(1), args.get(2), args.get(3)) {
            (Some(DistControl::Size), 4, Some(s), Some(r), Some(fp)) => {
                weight_size(runtime, s, r, fp)
            }
            (Some(DistControl::Size), ..) => Err(invalid("expected dist('size',S,R,FP)")),
            (Some(_), ..) => Err(unsupported()),
            (None, ..) => Err(invalid("unknown legacy neural-network dist command")),
        };
    }
    match (args.len(), args.get(1)) {
        (1, _) => positions(runtime, first),
        (2, Some(inputs)) => weights(runtime, first, inputs),
        (3, _) => Err(unsupported()),
        _ => Err(invalid(
            "expected dist(pos), dist(W,P), or dist('size',S,R,FP)",
        )),
    }
}

pub(super) fn weights(
    runtime: Option<&RuntimeContext>,
    w: &Value,
    p: &Value,
) -> BuiltinResult<RootedValue> {
    pairwise(
        runtime,
        Coordinates::new(w, ObservationAxis::Rows)?,
        Coordinates::new(p, ObservationAxis::Columns)?,
    )
}

pub(super) fn positions(
    runtime: Option<&RuntimeContext>,
    pos: &Value,
) -> BuiltinResult<RootedValue> {
    let columns = Coordinates::new(pos, ObservationAxis::Columns)?;
    pairwise(runtime, columns, columns)
}

/// The documented size form accepts an empty parameter structure.
/// Neither arbitrary FP validation nor alternative calling forms are inferred.
pub(super) fn weight_size(
    runtime: Option<&RuntimeContext>,
    s: &Value,
    r: &Value,
    fp: &Value,
) -> BuiltinResult<RootedValue> {
    if !matches!(fp, Value::Struct(params) if params.fields.is_empty()) {
        return Err(invalid(
            "expected an empty scalar function-parameter structure",
        ));
    }
    let dimensions = [dimension(s)?, dimension(r)?];
    output::double_matrix(runtime, [1, 2], |index, _| Ok(dimensions[index]))
}

fn dimension(value: &Value) -> BuiltinResult<f64> {
    let layout = Coordinates::new(value, ObservationAxis::Columns)?;
    let [dimension] = layout.data else {
        return Err(invalid("weight dimensions must be scalar double values"));
    };
    if !dimension.is_finite() || *dimension < 0.0 || dimension.fract() != 0.0 {
        return Err(invalid(
            "weight dimensions must be finite nonnegative integers",
        ));
    }
    // No numeric cast or matrix allocation depends on the dimensions: the
    // command returns the supplied double counts in a length-two row.
    Ok(*dimension)
}

fn pairwise(
    runtime: Option<&RuntimeContext>,
    left: Coordinates<'_>,
    right: Coordinates<'_>,
) -> BuiltinResult<RootedValue> {
    if left.features != right.features {
        return Err(invalid("the coordinate extents of the inputs do not match"));
    }
    output::double_matrix(
        runtime,
        [left.observations, right.observations],
        |index, check| {
            // Empty output dimensions do not call this initializer. Linear
            // storage is column-major even when one input observation is a row.
            let row = index % left.observations;
            let col = index / left.observations;
            try_scaled_lp_from_differences(left.features, 2.0, |feature| {
                if feature.is_multiple_of(1024) {
                    check()?;
                }
                Ok(left.coordinate(row, feature) - right.coordinate(col, feature))
            })
        },
    )
}

enum ObservationAxis {
    Rows,
    Columns,
}

#[derive(Clone, Copy)]
struct Coordinates<'a> {
    data: &'a [f64],
    observations: usize,
    features: usize,
    observation_stride: usize,
    feature_stride: usize,
}

impl<'a> Coordinates<'a> {
    fn new(value: &'a Value, axis: ObservationAxis) -> BuiltinResult<Self> {
        let (data, rows, columns) = match value {
            Value::Num(value) => (std::slice::from_ref(value), 1, 1),
            Value::Tensor(tensor) if effective_rank(tensor.shape()) <= 2 => {
                let data = tensor.as_f64_slice().ok_or_else(double_input)?;
                let (rows, columns) = match tensor.shape() {
                    [] if data.len() == 1 => (1, 1),
                    [] => (0, 0),
                    [columns] => (1, *columns),
                    [rows, columns, ..] => (*rows, *columns),
                };
                (data, rows, columns)
            }
            _ => return Err(double_input()),
        };
        if rows.checked_mul(columns) != Some(data.len()) {
            return Err(invalid("invalid dense matrix layout"));
        }
        let (observations, features, observation_stride, feature_stride) = match axis {
            ObservationAxis::Rows => (rows, columns, 1, rows),
            ObservationAxis::Columns => (columns, rows, rows, 1),
        };
        Ok(Self {
            data,
            observations,
            features,
            observation_stride,
            feature_stride,
        })
    }

    fn coordinate(self, observation: usize, feature: usize) -> f64 {
        self.data[observation * self.observation_stride + feature * self.feature_stride]
    }
}

fn invalid(detail: &'static str) -> RuntimeError {
    let mut error = build_runtime_error(format!("dist: {detail}"))
        .with_builtin("dist")
        .with_identifier(
            DIST_INVALID_INPUT
                .identifier
                .expect("dist input identifier"),
        )
        .build();
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error
}

fn unsupported() -> RuntimeError {
    let mut error = build_runtime_error(DIST_UNSUPPORTED_FORM.message)
        .with_builtin("dist")
        .with_identifier(
            DIST_UNSUPPORTED_FORM
                .identifier
                .expect("dist form identifier"),
        )
        .build();
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error
}

fn double_input() -> RuntimeError {
    invalid("expected a dense host double matrix")
}
