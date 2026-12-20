//! Explicit random streams store their engine words on a shared handle.
//! Copying a handle shares the cursor. No draw swaps the session generator.
use super::*;
use crate::builtins::common::random_args::{
    extract_constructor_dimensions, normalize_constructor_shape,
};
use runmat_types::StaticClassIdentity;
use runmat_value::{CharArray, HandleRef, UnboundedObjectBuilder};
const CLASS: StaticClassIdentity = StaticClassIdentity::new("RandStream");
const NAMES: &[(&str, &str)] = &[
    ("mt19937ar", "twister"),
    ("dsfmt19937", "simdTwister"),
    ("mrg32k3a", "combRecursive"),
    ("mlfg6331_64", "multFibonacci"),
    ("philox4x32_10", "philox"),
    ("threefry4x64_20", "threefry"),
    ("mcg16807", "v4"),
    ("swb2712", "v5uniform"),
    ("shr3cong", "v5normal"),
];
fn invalid(reason: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("RandStream: {reason}"))
        .with_identifier("RunMat:RandStream:InvalidArgument")
        .build()
}
fn generator(v: &Value) -> BuiltinResult<(&'static str, Option<random::EngineKind>)> {
    let s = keyword_of(v)?.ok_or_else(|| invalid("expected generator name"))?;
    let &(name, alias) = NAMES
        .iter()
        .find(|(name, alias)| name.eq_ignore_ascii_case(&s) || alias.eq_ignore_ascii_case(&s))
        .ok_or_else(|| invalid("unknown generator"))?;
    Ok((
        name,
        if alias == "twister" {
            None
        } else {
            Some(
                random::EngineKind::from_name(alias)
                    .ok_or_else(|| invalid("generator unavailable"))?,
            )
        },
    ))
}
fn object(name: &str, snapshot: RngSnapshot) -> BuiltinResult<Value> {
    let Value::Struct(fields) = snapshot_to_value(snapshot)? else {
        return Err(invalid("missing state"));
    };
    let mut obj = UnboundedObjectBuilder::new(CLASS);
    obj.insert("Type".into(), Value::CharArray(CharArray::new_row(name)));
    for key in ["State", "Seed"] {
        obj.insert(
            key.into(),
            fields
                .fields
                .get(key)
                .ok_or_else(|| invalid("invalid snapshot"))?
                .clone(),
        );
    }
    Ok(Value::Object(obj.finish()))
}
#[runtime_builtin(
    name = "RandStream",
    binding_variant = "default",
    builtin_path = "crate::builtins::stats::random::rng::stream"
)]
async fn randstream_builtin(
    generator_name: Value,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = crate::context::legacy::active();
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "RandStream",
        "stream handles require host storage",
    )?;
    let entry = &runmat_builtins::RANDSTREAM_CATALOG_ENTRY;
    crate::output_count::validate_fixed_outputs(
        entry.descriptor,
        &entry.descriptor.errors[1],
        "RandStream",
    )?;
    let (name, kind) = generator(&generator_name)?;
    let seed = match args.len() {
        0 => 0,
        2 if keyword_of(&args[0])?.as_deref() == Some("seed") => {
            if keyword_of(&args[1])?.as_deref() == Some("shuffle") {
                shuffle_seed(runtime.as_ref())? & u32::MAX as u64
            } else {
                let n = parse_seed_scalar(&args[1], "RandStream")?;
                if n >= MATLAB_SEED_UPPER_BOUND {
                    return Err(invalid("seed must fit uint32"));
                }
                n
            }
        }
        _ => return Err(invalid("expected Seed and its value")),
    };
    let state = match kind {
        Some(k) => random::RandomState::seeded_engine(k, seed),
        None => random::RandomState::seeded(seed),
    };
    let target = runmat_gc::gc_allocate(object(name, RngSnapshot::new(state, Some(seed)))?)
        .map_err(invalid)?;
    Ok(Value::HandleObject(HandleRef {
        class_name: CLASS.into(),
        target,
        valid: true,
    }))
}
pub(crate) async fn draw(
    args: &crate::call::BuiltinArguments,
    normal: bool,
) -> BuiltinResult<Option<Value>> {
    let Some(Value::HandleObject(handle)) = args.get(0) else {
        return Ok(None);
    };
    if !handle.class_name.is(CLASS) {
        return Ok(None);
    }
    if !handle.valid {
        return Err(invalid("deleted stream"));
    }
    let runtime = crate::context::legacy::active();
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "RandStream",
        "stream draws require host storage",
    )?;
    let mut end = args.len();
    let single = match keyword_of(&args[end - 1])?.as_deref() {
        Some("single") => {
            end -= 1;
            true
        }
        Some("double") => {
            end -= 1;
            false
        }
        _ => false,
    };
    let mut dims = vec![];
    for i in 1..end {
        let values = extract_constructor_dimensions(&args[i], "RandStream")
            .await
            .map_err(invalid)?
            .ok_or_else(|| invalid("expected dimensions"))?;
        if values.is_column_vector || (end > 2 && values.values.len() != 1) {
            return Err(invalid("expected a row vector or scalar dimensions"));
        }
        dims.extend(values.values);
    }
    let shape = if end == 1 {
        vec![1, 1]
    } else {
        normalize_constructor_shape(dims)
    };
    let n = shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| invalid("shape overflow"))?;
    let mut data = Vec::new();
    data.try_reserve_exact(n).map_err(invalid)?;
    runmat_gc::gc_with_value_mut(&handle.target, |target| -> BuiltinResult<Option<Value>> {
        let Value::Object(obj) = target else {
            return Err(invalid("invalid stream handle"));
        };
        let get = |name: &str| {
            obj.properties()
                .get(name)
                .ok_or_else(|| invalid("missing stream property"))
        };
        let (name, kind) = generator(get("Type")?)?;
        let seed = parse_seed_scalar(get("Seed")?, "RandStream")?;
        let words = get("State")?;
        let mut state = match kind {
            Some(k) => parse_engine_state(k, words)?,
            None => parse_mt_state(words)?,
        };
        state.prepare_mutation(runtime.as_ref())?;
        for i in 0..n {
            if i % 4096 == 0 && runtime.as_ref().is_some_and(|r| r.is_cancelled()) {
                return Err(invalid("draw cancelled"));
            }
            let value = if normal {
                random::next_normal(&mut state)
            } else {
                random::next_uniform_state(&mut state)
            };
            data.push(if single && !normal {
                random::single_open_unit(value)
            } else {
                value
            });
        }
        let output = if single {
            Value::Tensor(
                Tensor::from_f32(data.into_iter().map(|x| x as f32).collect(), shape)
                    .map_err(invalid)?,
            )
        } else if shape == [1, 1] {
            Value::Num(data[0])
        } else {
            Value::Tensor(Tensor::new(data, shape).map_err(invalid)?)
        };
        *target = object(name, RngSnapshot::new(state, Some(seed)))?;
        Ok(Some(output))
    })
    .map_err(invalid)?
}
