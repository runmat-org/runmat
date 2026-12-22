use runmat_execution::{PoolBackend, PoolRequest};
use runmat_value::{NumericScalar, Tensor, Value};

use crate::context::RuntimeContext;
use crate::RuntimeError;

const IDENT_PARPOOL_INVALID_INPUT: &str = "RunMat:parpool:InvalidInput";
const IDENT_GCP_INVALID_INPUT: &str = "RunMat:gcp:InvalidInput";

pub async fn ensure(
    context: &RuntimeContext,
    arguments: crate::call::FunctionArgumentView<'_>,
) -> Result<Value, RuntimeError> {
    let (positional, attachments) = match arguments.split_last() {
        Some((paths, prefix)) if prefix.last().is_some_and(is_attached_files) => {
            let (_, positional) = prefix.split_last().expect("matched AttachedFiles option");
            (positional, Some(paths))
        }
        _ => (arguments, None),
    };
    // `parpool(cluster)` starts the cluster's PreferredPoolNumWorkers
    // workers; `parpool(cluster, poolsize)` starts poolsize, at most the
    // cluster's NumWorkers.
    let (request, minimum) = match positional.split_first() {
        Some((cluster, rest)) if crate::parallel::cluster::is_cluster(cluster) => {
            cluster_pool_request(context, cluster, rest)?
        }
        _ => parse_pool_request(positional)?,
    };
    let paths = attachments
        .map(|value| {
            crate::execution::pinned_attachment_paths(
                value,
                context,
                crate::execution::AttachmentCaller::Pool,
            )
        })
        .transpose()?
        .unwrap_or_default();
    if !paths.is_empty() {
        let snapshot = context
            .execution()
            .ensure_pool_with_attachment_inputs(request, minimum, paths, context)
            .map_err(|error| execution_error("parpool", error))?
            .await
            .map_err(|error| execution_error("parpool", error))?;
        return Ok(Value::Pool(snapshot.into()));
    }
    let previous = context
        .execution()
        .current_pool()
        .map_err(|error| execution_error("parpool", error))?;
    let snapshot = match minimum {
        Some(minimum) => context.execution().ensure_pool_range(
            request.backend,
            minimum,
            request.workers.expect("parsed range has an upper bound"),
            request.num_threads,
        ),
        None => context.execution().ensure_pool(request),
    }
    .map_err(|error| execution_error("parpool", error))?;
    if let Some(previous) = previous.filter(|previous| previous.handle != snapshot.handle) {
        crate::parallel::lease::retire_pool(context, &previous.handle)?;
    }
    Ok(Value::Pool(snapshot.into()))
}

fn is_attached_files(value: &Value) -> bool {
    const OPTION: &str = "AttachedFiles";
    match value {
        Value::String(text) => text.as_str() == Some(OPTION),
        Value::StringArray(array) if array.validate_layout().is_ok() => {
            matches!(array.data(), [text] if text.as_str() == Some(OPTION))
        }
        Value::CharArray(row)
            if row.rows == 1 && row.cols == OPTION.len() && row.validate_layout().is_ok() =>
        {
            row.data()
                .iter()
                .map(|unit| unit.raw())
                .eq(OPTION.encode_utf16())
        }
        _ => false,
    }
}

pub fn current(
    context: &RuntimeContext,
    arguments: crate::call::FunctionArgumentView<'_>,
) -> Result<Value, RuntimeError> {
    let create = match (arguments.len(), arguments.first()) {
        (0, _) => true,
        (1, Some(value)) if text(value).as_deref() == Some("nocreate") => false,
        _ => {
            return Err(crate::runtime_error::semantic_error(
                IDENT_GCP_INVALID_INPUT,
                "gcp accepts no arguments or the option 'nocreate'",
            ))
        }
    };
    let snapshot = if create {
        Some(
            context
                .execution()
                .ensure_pool(PoolRequest::automatic())
                .map_err(|error| execution_error("gcp", error))?,
        )
    } else {
        context
            .execution()
            .current_pool()
            .map_err(|error| execution_error("gcp", error))?
    };
    Ok(snapshot
        .map(|snapshot| Value::Pool(snapshot.into()))
        .unwrap_or_else(empty_double))
}

pub fn close(
    context: &RuntimeContext,
    pool: &runmat_execution::PoolHandle,
) -> Result<(), RuntimeError> {
    context
        .execution()
        .close_pool(pool)
        .map_err(|error| execution_error("delete", error))?;
    crate::parallel::lease::retire_pool(context, pool)
}

fn cluster_pool_request(
    context: &RuntimeContext,
    cluster: &Value,
    rest: crate::call::FunctionArgumentView<'_>,
) -> Result<(PoolRequest, Option<u32>), RuntimeError> {
    let invalid = |message: String| {
        crate::runtime_error::semantic_error(IDENT_PARPOOL_INVALID_INPUT, message)
    };
    if crate::parallel::cluster::class::session_cluster(context, cluster)
        .is_some_and(|(_, s)| s.scheduler.is_some())
    {
        return Err(invalid(
            "scheduler clusters require independent jobs".into(),
        ));
    }
    let (Some(preferred), Some(workers)) = (
        crate::parallel::cluster::class::preferred_pool_size(context, cluster),
        crate::parallel::cluster::class::cluster_num_workers(context, cluster),
    ) else {
        return Err(invalid(
            "parpool requires a local cluster object that parcluster returned in this session"
                .into(),
        ));
    };
    let (minimum, size) = match (rest.len(), rest.first()) {
        (0, _) => (None, preferred),
        (1, Some(value)) => worker_size(value).ok_or_else(|| {
            invalid("parpool worker size must be a positive integer scalar or ordered two-element vector".into())
        })?,
        _ => {
            return Err(invalid(
                "parpool(cluster) accepts at most a pool size".into(),
            ))
        }
    };
    // Each pool worker starts with the cluster's `NumThreads`.
    let num_threads = crate::parallel::cluster::class::session_cluster(context, cluster)
        .and_then(|(_, settings)| settings.num_threads);
    if minimum.unwrap_or(size) > workers {
        return Err(invalid(format!(
            "parpool cannot start {} workers on a cluster with NumWorkers {workers}",
            minimum.unwrap_or(size)
        )));
    }
    Ok((
        PoolRequest {
            num_threads,
            backend: None,
            workers: Some(size.min(workers)),
        },
        minimum,
    ))
}

fn parse_pool_request(
    arguments: crate::call::FunctionArgumentView<'_>,
) -> Result<(PoolRequest, Option<u32>), RuntimeError> {
    match (arguments.len(), arguments.get(0), arguments.get(1)) {
        (0, _, _) => Ok((PoolRequest::automatic(), None)),
        (1, Some(value), _) => {
            if let Some((minimum, workers)) = worker_size(value) {
                return Ok((
                    PoolRequest {
                        num_threads: None,
                        backend: None,
                        workers: Some(workers),
                    },
                    minimum,
                ));
            }
            let backend = text(value).and_then(|name| backend(&name)).ok_or_else(|| {
                crate::runtime_error::semantic_error(
                    IDENT_PARPOOL_INVALID_INPUT,
                    "parpool expects a positive worker count, ordered worker range, or supported pool kind",
                )
            })?;
            Ok((
                PoolRequest {
                    num_threads: None,
                    backend,
                    workers: None,
                },
                None,
            ))
        }
        (2, Some(kind), Some(workers)) => {
            let kind = text(kind).ok_or_else(|| {
                crate::runtime_error::semantic_error(
                    IDENT_PARPOOL_INVALID_INPUT,
                    "parpool pool kind must be text",
                )
            })?;
            let (minimum, workers) = worker_size(workers).ok_or_else(|| {
                crate::runtime_error::semantic_error(
                    IDENT_PARPOOL_INVALID_INPUT,
                    "parpool worker size must be a positive integer scalar or ordered two-element vector",
                )
            })?;
            let backend = backend(&kind).ok_or_else(|| {
                crate::runtime_error::semantic_error(
                    IDENT_PARPOOL_INVALID_INPUT,
                    format!("parpool does not support pool kind '{kind}' in this host"),
                )
            })?;
            Ok((
                PoolRequest {
                    num_threads: None,
                    backend,
                    workers: Some(workers),
                },
                minimum,
            ))
        }
        _ => Err(crate::runtime_error::semantic_error(
            IDENT_PARPOOL_INVALID_INPUT,
            "parpool accepts at most a pool kind and worker count",
        )),
    }
}

fn backend(name: &str) -> Option<Option<PoolBackend>> {
    match name.trim().to_ascii_lowercase().as_str() {
        "local" | "automatic" => Some(None),
        "processes" | "localprocesses" | "local-processes" => {
            Some(Some(PoolBackend::LocalProcesses))
        }
        "threads" => Some(Some(PoolBackend::LocalThreads)),
        "browser" | "browserworkers" | "browser-workers" => Some(Some(PoolBackend::BrowserWorkers)),
        "remote" => Some(Some(PoolBackend::Remote)),
        _ => None,
    }
}

fn worker_size(value: &Value) -> Option<(Option<u32>, u32)> {
    worker_bounds(value, numeric_worker_count)
}

pub(super) fn worker_bounds<T: Ord>(
    value: &Value,
    count: fn(NumericScalar) -> Option<T>,
) -> Option<(Option<T>, T)> {
    if let Value::Tensor(tensor) = value {
        let shape = tensor.shape();
        if shape.iter().skip(2).any(|&size| size != 1)
            || shape.iter().take(2).filter(|&&size| size != 1).count() > 1
        {
            return None;
        }
        return match tensor.len() {
            1 => Some((None, count(tensor.numeric_value_at(0)?)?)),
            2 => {
                let minimum = count(tensor.numeric_value_at(0)?)?;
                let maximum = count(tensor.numeric_value_at(1)?)?;
                (minimum <= maximum).then_some((Some(minimum), maximum))
            }
            _ => None,
        };
    }
    let count = match value {
        Value::Num(value) => count(NumericScalar::F64(*value)),
        Value::Int(value) => count(value.clone().into()),
        _ => None,
    }?;
    Some((None, count))
}

pub(super) fn numeric_worker_count(value: NumericScalar) -> Option<u32> {
    match value {
        NumericScalar::F32(value) => numeric_worker_count(NumericScalar::F64(value as f64)),
        NumericScalar::F64(value)
            if value.is_finite()
                && value >= 1.0
                && value.fract() == 0.0
                && value <= u32::MAX as f64 =>
        {
            Some(value as u32)
        }
        value => value
            .into_int_value()?
            .try_to_u64()
            .and_then(|value| (value > 0).then(|| u32::try_from(value).ok()).flatten()),
    }
}

fn text(value: &Value) -> Option<String> {
    String::try_from(value)
        .ok()
        .map(|value| value.trim().to_ascii_lowercase())
}

fn empty_double() -> Value {
    Value::Tensor(Tensor::zeros(vec![0, 0]))
}

fn execution_error(
    operation: &str,
    error: crate::execution::ExecutionServiceError,
) -> RuntimeError {
    let identifier = match operation {
        "parpool" => "RunMat:parpool:ExecutionService",
        "gcp" => "RunMat:gcp:ExecutionService",
        "delete" => "RunMat:delete:ExecutionService",
        _ => "RunMat:parallel:ExecutionService",
    };
    crate::build_runtime_error(format!("{operation}: {error}"))
        .with_builtin(operation)
        .with_identifier(identifier)
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_ranges_validate_shape_order_and_exact_values() {
        let range = |values: Vec<f64>, shape: Vec<usize>| {
            Value::Tensor(Tensor::new(values, shape).unwrap())
        };
        assert_eq!(
            worker_size(&range(vec![1., 4.], vec![1, 2])),
            Some((Some(1), 4))
        );
        assert_eq!(
            worker_size(&range(vec![2., 4.], vec![2, 1])),
            Some((Some(2), 4))
        );
        for value in [
            range(vec![4., 1.], vec![1, 2]),
            range(vec![0., 1.], vec![1, 2]),
            range(vec![1., 2.5], vec![1, 2]),
            range(vec![1., f64::INFINITY], vec![1, 2]),
            range(vec![1., 2.], vec![1, 1, 2]),
            range(vec![1., 2., 3., 4.], vec![2, 2]),
        ] {
            assert_eq!(worker_size(&value), None);
        }
        assert_eq!(numeric_worker_count(NumericScalar::U64(u64::MAX)), None);
        assert_eq!(numeric_worker_count(NumericScalar::I64(-1)), None);
        assert_eq!(numeric_worker_count(NumericScalar::F32(2.)), Some(2));
    }
}
