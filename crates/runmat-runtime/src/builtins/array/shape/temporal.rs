//! Shape and order operations keep temporal metadata. Zoned values travel
//! as positions or exact instant ranks to avoid rounding subsecond times.
use crate::builtins::{datetime, duration};
use crate::{BuiltinResult, RuntimeError};
use runmat_value::{
    zoned_datetime::{PosixInstant, ZonedArray},
    Tensor, Value,
};

pub(crate) enum Storage {
    Duration(String),
    Civil(String),
    Zoned {
        format: String,
        zone: String,
        instants: Vec<PosixInstant>,
    },
}

fn invalid(message: impl Into<String>) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_identifier("RunMat:datetime:InvalidInput")
        .build()
}
pub(crate) fn supported(v: &Value) -> bool {
    matches!(v,Value::Object(obj) if obj.is_class(runmat_types::standard::DATETIME)||obj.is_class(runmat_types::standard::DURATION))
}
pub(crate) fn project(v: &Value, ordered: bool) -> BuiltinResult<(Tensor, Storage)> {
    if duration::is_duration_object(v) {
        return Ok((
            duration::duration_tensor_from_duration_value(v)?,
            Storage::Duration(duration::duration_format_from_value(v)?),
        ));
    }
    let Value::Object(obj) = v else {
        return Err(invalid("expected temporal input"));
    };
    let format = datetime::datetime_format_from_value(v)?;
    let Some(zoned) = ZonedArray::from_object(obj).map_err(invalid)? else {
        return Ok((
            datetime::serial_tensor_for_object(obj)?,
            Storage::Civil(format),
        ));
    };
    let mut instants = Vec::with_capacity(zoned.len());
    let mut data = Vec::with_capacity(zoned.len());
    for k in 0..zoned.len() {
        if let Some(t) = zoned.at(k).map_err(invalid)? {
            data.push(instants.len() as f64);
            instants.push(t);
        } else {
            data.push(f64::NAN);
        }
    }
    if ordered {
        let mut sorted = instants.clone();
        sorted.sort_unstable();
        sorted.dedup();
        for x in data.iter_mut().filter(|x| !x.is_nan()) {
            *x = sorted
                .binary_search(&instants[*x as usize])
                .map_err(|_| invalid("invalid instant rank"))? as f64;
        }
        instants = sorted;
    }
    Ok((
        Tensor::new(data, zoned.shape().to_vec()).map_err(invalid)?,
        Storage::Zoned {
            format,
            zone: zoned.zone().to_owned(),
            instants,
        },
    ))
}

impl Storage {
    pub(crate) async fn restore(self, values: Tensor) -> BuiltinResult<Value> {
        let runtime = crate::context::legacy::active();
        match self {
            Self::Duration(format) => {
                duration::duration_object_from_days_tensor(runtime.as_ref(), values, format)
            }
            Self::Civil(format) => {
                datetime::datetime_object_from_serial_tensor(runtime.as_ref(), values, format)
            }
            Self::Zoned {
                format,
                zone,
                instants,
            } => {
                let times = values
                    .materialize_f64()
                    .into_iter()
                    .map(|x| {
                        if x.is_nan() {
                            return Ok(None);
                        }
                        if x < 0. || x.fract() != 0. {
                            return Err(invalid("invalid temporal position"));
                        }
                        instants
                            .get(x as usize)
                            .copied()
                            .map(Some)
                            .ok_or_else(|| invalid("temporal position out of bounds"))
                    })
                    .collect::<BuiltinResult<Vec<_>>>()?;
                datetime::datetime_object_from_zoned_instants_shaped(
                    runtime.as_ref(),
                    &zone,
                    values.shape(),
                    &format,
                    &times,
                )
                .await
            }
        }
    }
}
