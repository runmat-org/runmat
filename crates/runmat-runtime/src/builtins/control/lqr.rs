//! Standard real `lqr` state-feedback gain synthesis.

use nalgebra::DMatrix;
use num_complex::Complex64;
use runmat_builtins::{
    BuiltinErrorDescriptor, LQR_ERROR_INTERNAL, LQR_ERROR_INVALID_ARGUMENT,
    LQR_ERROR_INVALID_MODEL, LQR_ERROR_UNSUPPORTED_MODEL, LQR_INTEGER_MATRIX_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{ObjectInstance, Tensor, Value};

use crate::builtins::common::{
    spec::{
        BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
        ReductionNaN, ResidencyPolicy, ShapeRequirements,
    },
    tensor,
};
use crate::builtins::control::tf_model::{
    output_complex_column, state_matrix_dimensions, validate_sample_time, SS_CLASS,
};
use crate::context::host_allocation::{
    HostAllocationError, HostAllocationPolicy, HostAllocationReceipt,
};
use crate::{build_runtime_error, dispatcher, BuiltinResult};

const BUILTIN_NAME: &str = "lqr";

mod error;
mod gain;
mod managed_input;
mod managed_output;
mod managed_request;
mod managed_validation;
mod managed_weights;
mod standard_matrix;
mod validation;
mod weights;

pub(in crate::builtins::control) use error::RiccatiApi;
use error::RiccatiIssue;
pub(in crate::builtins::control) use managed_request::ManagedRiccatiRequest;

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::control::lqr")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: BUILTIN_NAME,
    op_kind: GpuOpKind::Custom("control-lqr"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "lqr gathers GPU-resident matrices and solves the dense Riccati equation on the host.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::control::lqr")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: BUILTIN_NAME,
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "LQR synthesis is a control solver and does not participate in elementwise fusion.",
};

#[runtime_builtin(
    name = "lqr",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::control::lqr"
)]
async fn lqr_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    first: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let out_count = crate::output_count::current_output_count();
    if let Some(out_count) = out_count {
        if out_count > 3 {
            return Err(lqr_error(
                &LQR_ERROR_INVALID_ARGUMENT,
                "lqr supports at most three outputs",
            ));
        }
    }
    // Preserve call-shape errors ahead of compatibility admission, without
    // touching any resident operand or state-space property.
    let valid_arity = if matches!(&first, Value::Object(object) if object.is_class(SS_CLASS)) {
        (2..=3).contains(&rest.len())
    } else {
        (3..=4).contains(&rest.len())
    };
    if !valid_arity {
        return Err(lqr_error(
            &LQR_ERROR_INVALID_ARGUMENT,
            "lqr expects (A,B,Q,R[,N]) or (sys,Q,R[,N])",
        ));
    }
    if integer_matrix_extension_required(&first, rest.view()) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &LQR_INTEGER_MATRIX_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if HostAllocationReceipt::policy(runtime.as_ref())
        .map_err(|error| RiccatiApi::Lqr.admission(runtime.as_ref(), error))?
        == HostAllocationPolicy::Managed
    {
        let runtime = runtime.as_ref().ok_or_else(|| {
            RiccatiApi::Lqr.admission(None, HostAllocationError::MissingManagedOwner)
        })?;
        return ManagedRiccatiRequest::from_lqr(first, rest, runtime)?
            .execute(out_count, runtime)
            .await;
    }
    let eval = LqrRequest::parse(first, rest, runtime.as_ref())
        .await?
        .solve(runtime.as_ref())
        .await?;
    if let Some(out_count) = out_count {
        return Ok(crate::output_count::output_list_with_padding(
            out_count,
            eval.into_outputs(out_count)?,
        ));
    }
    eval.into_outputs(1)?
        .into_iter()
        .next()
        .ok_or_else(|| lqr_error(&LQR_ERROR_INTERNAL, "LQR produced no gain output"))
}

fn integer_matrix_extension_required(
    first: &Value,
    rest: crate::call::FunctionArgumentView<'_>,
) -> bool {
    match first {
        Value::Object(object) if object.is_class(SS_CLASS) => ["A", "B"]
            .into_iter()
            .filter_map(|name| object.properties().get(name))
            .chain(rest.iter())
            .any(is_typed_real_integer_matrix),
        Value::Object(_) => false,
        _ => std::iter::once(first)
            .chain(rest.iter())
            .any(is_typed_real_integer_matrix),
    }
}

fn is_typed_real_integer_matrix(value: &Value) -> bool {
    match value {
        Value::Int(_) => true,
        Value::Tensor(tensor) => tensor.integer_storage().is_some(),
        Value::GpuTensor(handle) => {
            runmat_accelerate_api::handle_integer_type(handle).is_some()
                && runmat_accelerate_api::handle_storage(handle)
                    == runmat_accelerate_api::GpuTensorStorage::Real
        }
        _ => false,
    }
}

#[derive(Clone)]
struct RealMatrix {
    matrix: DMatrix<f64>,
}

impl RealMatrix {
    fn preflight(
        label: &'static str,
        value: &Value,
        api: RiccatiApi,
        runtime: Option<&crate::context::RuntimeContext>,
    ) -> BuiltinResult<()> {
        HostAllocationReceipt::policy(runtime).map_err(|error| api.admission(runtime, error))?;
        match value {
            Value::GpuTensor(handle)
                if runmat_accelerate_api::handle_storage(handle)
                    == runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved =>
            {
                Err(api.error(
                    RiccatiIssue::UnsupportedInput,
                    format!("{label} must contain real numeric values"),
                ))
            }
            Value::GpuTensor(_) => Ok(()),
            Value::Tensor(tensor) => Self::validate_tensor(label, tensor, api, runtime),
            Value::Num(value) if value.is_finite() => Ok(()),
            Value::Int(_) => Ok(()),
            Value::Num(_) => Err(api.error(
                RiccatiIssue::UnsupportedInput,
                format!("{label} must contain finite real values"),
            )),
            Value::Complex(_, _) | Value::ComplexTensor(_) => Err(api.error(
                RiccatiIssue::UnsupportedInput,
                format!("{label} must contain real numeric values"),
            )),
            other => Err(api.error(
                RiccatiIssue::UnsupportedInput,
                format!(
                    "{label} must be a real numeric matrix, got {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            )),
        }
    }

    async fn parse(
        label: &'static str,
        value: Value,
        api: RiccatiApi,
        runtime: Option<&crate::context::RuntimeContext>,
    ) -> BuiltinResult<Self> {
        if matches!(value, Value::Complex(_, _) | Value::ComplexTensor(_))
            || matches!(&value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_storage(handle) == runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved)
        {
            return Err(api.error(
                RiccatiIssue::UnsupportedInput,
                format!("{label} must contain real numeric values"),
            ));
        }
        // A provider/cancellation failure is operational, not a malformed
        // Riccati matrix. Preserve its typed source across host gathering.
        let gathered = dispatcher::gather_if_needed_async(&value).await?;
        Self::parse_host(label, gathered, api, runtime)
    }

    fn parse_host(
        label: &'static str,
        gathered: Value,
        api: RiccatiApi,
        runtime: Option<&crate::context::RuntimeContext>,
    ) -> BuiltinResult<Self> {
        let tensor = match gathered {
            Value::Tensor(tensor) => tensor::integer_tensor_to_f64(tensor).map_err(|err| {
                api.error(
                    RiccatiIssue::Internal,
                    format!("failed to normalize {label}: {err}"),
                )
            })?,
            Value::Num(n) => Tensor::new(vec![n], vec![1, 1]).map_err(|err| {
                api.error(
                    RiccatiIssue::Internal,
                    format!("failed to build scalar tensor: {err}"),
                )
            })?,
            Value::Int(i) => Tensor::new(vec![i.to_f64()], vec![1, 1]).map_err(|err| {
                api.error(
                    RiccatiIssue::Internal,
                    format!("failed to build scalar tensor: {err}"),
                )
            })?,
            Value::Complex(_, _) | Value::ComplexTensor(_) => {
                return Err(api.error(
                    RiccatiIssue::UnsupportedInput,
                    format!("{label} must contain real numeric values"),
                ));
            }
            other => {
                return Err(api.error(
                    RiccatiIssue::UnsupportedInput,
                    format!(
                        "{label} must be a real numeric matrix, got {__vt_other}",
                        __vt_other = crate::value_text!(other)
                    ),
                ));
            }
        };
        Self::from_tensor(label, tensor, api, runtime)
    }

    fn from_tensor(
        label: &'static str,
        tensor: Tensor,
        api: RiccatiApi,
        runtime: Option<&crate::context::RuntimeContext>,
    ) -> BuiltinResult<Self> {
        Self::validate_tensor(label, &tensor, api, runtime)?;
        HostAllocationReceipt::policy(runtime).map_err(|error| api.admission(runtime, error))?;
        let values = tensor::tensor_values_f64_cow(&tensor);
        let (rows, cols) = state_matrix_dimensions(&tensor);
        Ok(Self {
            matrix: DMatrix::from_column_slice(rows, cols, &values),
        })
    }

    fn validate_tensor(
        label: &'static str,
        tensor: &Tensor,
        api: RiccatiApi,
        runtime: Option<&crate::context::RuntimeContext>,
    ) -> BuiltinResult<()> {
        if tensor.shape().len() > 2 {
            return Err(api.error(
                RiccatiIssue::InvalidDimensions,
                format!(
                    "{label} must be a 2-D matrix, got shape {:?}",
                    tensor.shape()
                ),
            ));
        }
        let values = tensor::tensor_values_f64_cow(tensor);
        for chunk in values.chunks(4096) {
            HostAllocationReceipt::policy(runtime)
                .map_err(|error| api.admission(runtime, error))?;
            if chunk.iter().any(|value| !value.is_finite()) {
                return Err(api.error(
                    RiccatiIssue::UnsupportedInput,
                    format!("{label} must contain finite real values"),
                ));
            }
        }
        Ok(())
    }

    fn rows(&self) -> usize {
        self.matrix.nrows()
    }

    fn cols(&self) -> usize {
        self.matrix.ncols()
    }
}

pub(in crate::builtins::control) struct LqrRequest {
    a: RealMatrix,
    b: RealMatrix,
    q: RealMatrix,
    r: RealMatrix,
    n: Option<RealMatrix>,
    domain: LqrDomain,
    api: RiccatiApi,
}

#[derive(Clone, Copy)]
pub(in crate::builtins::control) enum LqrDomain {
    Continuous,
    Discrete,
}

impl LqrRequest {
    async fn parse(
        first: Value,
        rest: crate::call::BuiltinArguments,
        runtime: Option<&crate::context::RuntimeContext>,
    ) -> BuiltinResult<Self> {
        match first {
            Value::Object(object) if object.is_class(SS_CLASS) => {
                Self::from_state_space_object(object, rest, runtime).await
            }
            Value::Object(_) => Err(lqr_error(
                &LQR_ERROR_UNSUPPORTED_MODEL,
                "lqr(sys,Q,R) requires a state-space ss model",
            )),
            a => Self::from_matrices(a, rest, runtime).await,
        }
    }

    async fn from_matrices(
        a: Value,
        mut rest: crate::call::BuiltinArguments,
        runtime: Option<&crate::context::RuntimeContext>,
    ) -> BuiltinResult<Self> {
        if !(3..=4).contains(&rest.len()) {
            return Err(lqr_error(
                &LQR_ERROR_INVALID_ARGUMENT,
                "expected lqr(A,B,Q,R) or lqr(A,B,Q,R,N)",
            ));
        }
        let b = rest.pop_front().expect("validated B");
        let q = rest.pop_front().expect("validated Q");
        let r = rest.pop_front().expect("validated R");
        Self::prepare_standard_matrix(
            a,
            b,
            q,
            Some(r),
            rest.pop_front(),
            LqrDomain::Continuous,
            RiccatiApi::Lqr,
            runtime,
        )
        .await
    }

    async fn from_state_space_object(
        object: ObjectInstance,
        mut rest: crate::call::BuiltinArguments,
        runtime: Option<&crate::context::RuntimeContext>,
    ) -> BuiltinResult<Self> {
        if !(2..=3).contains(&rest.len()) {
            return Err(lqr_error(
                &LQR_ERROR_INVALID_ARGUMENT,
                "expected lqr(sys,Q,R) or lqr(sys,Q,R,N)",
            ));
        }
        let q = rest.get(0).expect("validated Q");
        let r = rest.get(1).expect("validated R");
        let sample_time = scalar_property(&object, "Ts")?;
        validate_sample_time(sample_time, BUILTIN_NAME)?;
        let a_value = object
            .properties()
            .get("A")
            .ok_or_else(|| lqr_error(&LQR_ERROR_INVALID_MODEL, "ss object missing A property"))?;
        let b_value = object
            .properties()
            .get("B")
            .ok_or_else(|| lqr_error(&LQR_ERROR_INVALID_MODEL, "ss object missing B property"))?;
        for (label, value) in [("A", a_value), ("B", b_value), ("Q", q), ("R", r)] {
            RealMatrix::preflight(label, value, RiccatiApi::Lqr, runtime)?;
        }
        if let Some(n) = rest.get(2) {
            RealMatrix::preflight("N", n, RiccatiApi::Lqr, runtime)?;
        }
        let a = object.property("A").cloned().expect("preflighted A");
        let b = object.property("B").cloned().expect("preflighted B");
        let q = rest.pop_front().expect("validated Q");
        let r = rest.pop_front().expect("validated R");
        Self::prepare_standard_matrix(
            a,
            b,
            q,
            Some(r),
            rest.pop_front(),
            if sample_time > 0.0 {
                LqrDomain::Discrete
            } else {
                LqrDomain::Continuous
            },
            RiccatiApi::Lqr,
            runtime,
        )
        .await
    }

    pub(in crate::builtins::control) async fn solve(
        self,
        runtime: Option<&crate::context::RuntimeContext>,
    ) -> BuiltinResult<LqrEval> {
        validate_dimensions(&self)?;
        let api = self.api;
        let a = self.a.matrix;
        let b = self.b.matrix;
        let q = symmetric_part(self.q.matrix);
        let r = symmetric_part(self.r.matrix);
        let n = self
            .n
            .map(|matrix| matrix.matrix)
            .unwrap_or_else(|| DMatrix::<f64>::zeros(a.nrows(), b.ncols()));
        weights::validate(&q, &r, &n, api)?;
        let domain = match self.domain {
            LqrDomain::Continuous => {
                crate::builtins::math::linalg::factor::qz::riccati::RiccatiTimeDomain::Continuous
            }
            LqrDomain::Discrete => {
                crate::builtins::math::linalg::factor::qz::riccati::RiccatiTimeDomain::Discrete
            }
        };
        let factor = crate::builtins::math::linalg::factor::qz::riccati::stabilizing_subspace(
            a,
            b,
            q,
            r,
            n,
            domain,
            runtime,
            api.name(),
            |message| api.error(RiccatiIssue::SolverFailed, message),
        )
        .await?;
        validation::validate_solution(factor, self.domain, api)
    }
}

pub(in crate::builtins::control) struct LqrEval {
    k: DMatrix<f64>,
    s: DMatrix<f64>,
    poles: Option<Vec<Complex64>>,
    api: RiccatiApi,
}

impl LqrEval {
    pub(in crate::builtins::control) fn into_outputs(
        self,
        count: usize,
    ) -> BuiltinResult<Vec<Value>> {
        let mut outputs = Vec::with_capacity(count.min(3));
        if count >= 1 {
            outputs.push(matrix_value_owned("K", self.k, self.api)?);
        }
        if count >= 2 {
            outputs.push(matrix_value_owned("S", self.s, self.api)?);
        }
        if count >= 3 {
            outputs.push(output_complex_column(
                self.poles.ok_or_else(|| {
                    self.api
                        .error(RiccatiIssue::Internal, "closed-loop poles missing")
                })?,
                self.api.name(),
            )?);
        }
        Ok(outputs)
    }

    pub(in crate::builtins::control) fn into_care_outputs(
        self,
        count: usize,
    ) -> BuiltinResult<Vec<Value>> {
        let mut outputs = Vec::with_capacity(count.min(3));
        if count >= 1 {
            outputs.push(matrix_value_owned("X", self.s, self.api)?);
        }
        if count >= 2 {
            outputs.push(output_complex_column(
                self.poles.ok_or_else(|| {
                    self.api
                        .error(RiccatiIssue::Internal, "closed-loop poles missing")
                })?,
                self.api.name(),
            )?);
        }
        if count >= 3 {
            outputs.push(matrix_value_owned("G", self.k, self.api)?);
        }
        Ok(outputs)
    }
}
fn validate_dimensions(request: &LqrRequest) -> BuiltinResult<()> {
    let api = request.api;
    let n = request.a.rows();
    let m = request.b.cols();
    if n == 0 {
        return Err(api.error(
            RiccatiIssue::InvalidDimensions,
            "A must have at least one state",
        ));
    }
    if request.a.cols() != n {
        return Err(api.error(
            RiccatiIssue::InvalidDimensions,
            format!(
                "A must be square, got {}x{}",
                request.a.rows(),
                request.a.cols()
            ),
        ));
    }
    if request.b.rows() != n || m == 0 {
        return Err(api.error(
            RiccatiIssue::InvalidDimensions,
            format!(
                "B must have {n} rows and at least one input, got {}x{}",
                request.b.rows(),
                request.b.cols()
            ),
        ));
    }
    if request.q.rows() != n || request.q.cols() != n {
        return Err(api.error(
            RiccatiIssue::InvalidDimensions,
            format!(
                "Q must be {n}x{n}, got {}x{}",
                request.q.rows(),
                request.q.cols()
            ),
        ));
    }
    if request.r.rows() != m || request.r.cols() != m {
        return Err(api.error(
            RiccatiIssue::InvalidDimensions,
            format!(
                "R must be {m}x{m}, got {}x{}",
                request.r.rows(),
                request.r.cols()
            ),
        ));
    }
    if let Some(cross) = &request.n {
        if cross.rows() != n || cross.cols() != m {
            return Err(api.error(
                RiccatiIssue::InvalidDimensions,
                format!("N must be {n}x{m}, got {}x{}", cross.rows(), cross.cols()),
            ));
        }
    }
    if !is_symmetric(&request.q.matrix, 1.0e-8) {
        return Err(api.error(RiccatiIssue::InvalidDimensions, "Q must be symmetric"));
    }
    if !is_symmetric(&request.r.matrix, 1.0e-8) {
        return Err(api.error(RiccatiIssue::InvalidDimensions, "R must be symmetric"));
    }
    Ok(())
}

fn closed_loop_poles(closed_loop: &DMatrix<f64>, api: RiccatiApi) -> BuiltinResult<Vec<Complex64>> {
    let complex = closed_loop.map(|value| Complex64::new(value, 0.0));
    let eigenvalues = complex.eigenvalues().ok_or_else(|| {
        api.error(
            RiccatiIssue::SolverFailed,
            "failed to compute closed-loop poles",
        )
    })?;
    Ok(eigenvalues.iter().copied().collect())
}

fn scalar_property(object: &ObjectInstance, name: &'static str) -> BuiltinResult<f64> {
    match object.properties().get(name) {
        Some(Value::Num(value)) => Ok(*value),
        Some(Value::Int(value)) => Ok(value.to_f64()),
        Some(Value::Tensor(tensor)) if tensor::is_scalar_tensor(tensor) => {
            Ok(tensor::tensor_value_f64(tensor, 0))
        }
        Some(other) => Err(lqr_error(
            &LQR_ERROR_INVALID_MODEL,
            format!(
                "ss object property {name} must be a scalar, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
        None => Err(lqr_error(
            &LQR_ERROR_INVALID_MODEL,
            format!("ss object missing {name} property"),
        )),
    }
}

fn matrix_value_owned(
    label: &'static str,
    matrix: DMatrix<f64>,
    api: RiccatiApi,
) -> BuiltinResult<Value> {
    let rows = matrix.nrows();
    let cols = matrix.ncols();
    Tensor::new(Vec::from(matrix.data), vec![rows, cols])
        .map(Value::Tensor)
        .map_err(|err| {
            api.error(
                RiccatiIssue::Internal,
                format!("failed to build {label} output tensor: {err}"),
            )
        })
}

fn symmetric_part(matrix: DMatrix<f64>) -> DMatrix<f64> {
    (&matrix + matrix.transpose()) * 0.5
}

fn is_symmetric(matrix: &DMatrix<f64>, tol: f64) -> bool {
    if matrix.nrows() != matrix.ncols() {
        return false;
    }
    for row in 0..matrix.nrows() {
        for col in (row + 1)..matrix.ncols() {
            let scale = matrix[(row, col)]
                .abs()
                .max(matrix[(col, row)].abs())
                .max(1.0);
            if (matrix[(row, col)] - matrix[(col, row)]).abs() > tol * scale {
                return false;
            }
        }
    }
    true
}

fn max_abs_matrix(matrix: &DMatrix<f64>) -> f64 {
    if matrix.iter().any(|value| !value.is_finite()) {
        return f64::INFINITY;
    }
    matrix
        .iter()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()))
}

fn lqr_error(
    error: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
) -> crate::RuntimeError {
    let builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    match error.identifier {
        Some(identifier) => builder.with_identifier(identifier).build(),
        None => builder.build(),
    }
}

#[cfg(test)]
mod tests;
