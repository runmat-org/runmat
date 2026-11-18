//! MATLAB runtime/version compatibility helpers.

use runmat_builtins::{
    BuiltinErrorDescriptor, ISDEPLOYED_INVALID_INPUT, VERSION_INVALID_INPUT,
    VER_LESS_THAN_INVALID_INPUT,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const RUNMAT_VERSION: &str = env!("CARGO_PKG_VERSION");

const RELEASE_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("matlabRelease");
static RELEASE_CLASS_REGISTERED: crate::class_registry::ClassRegistration =
    crate::class_registry::ClassRegistration::new(RELEASE_CLASS);

fn release_error(name: &str, message: &str) -> RuntimeError {
    build_runtime_error(format!("{name}: {message}"))
        .with_builtin(name)
        .with_identifier(format!("RunMat:{name}:InvalidArgument"))
        .build()
}

#[runtime_builtin(
    name = "matlabRelease",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::runtime_compat"
)]
async fn matlab_release_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    if !args.is_empty() {
        return Err(release_error("matlabRelease", "expected no inputs"));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(), "matlabRelease",
        "finite host-memory execution is unsupported; release property text, datetime NaT and class projection do not yet have a complete resource bound",
    )?;
    RELEASE_CLASS_REGISTERED.ensure(|| {
        let properties = ["Release", "Stage", "Update", "Date"]
            .into_iter()
            .map(|name| {
                (
                    name.into(),
                    crate::class_registry::RuntimeProperty {
                        name: name.into(),
                        is_static: false,
                        is_constant: false,
                        is_dependent: false,
                        get_access: runmat_types::MemberAccess::Public,
                        set_access: runmat_types::MemberAccess::Private,
                        default_value: None,
                    },
                )
            })
            .collect();
        crate::class_registry::register_builtin_class(
            RELEASE_CLASS,
            crate::class_registry::RuntimeClass {
                name: RELEASE_CLASS.into(),
                parent: None,
                properties,
                methods: Default::default(),
                events: Default::default(),
            },
        );
    });
    // The pin does not identify a MATLAB build date. A datetime NaT preserves
    // that uncertainty instead of inventing an installation or release date.
    let date = crate::builtins::datetime::datetime_object_from_serial_tensor(
        runtime.as_ref(),
        runmat_value::Tensor::new(vec![f64::NAN], vec![1, 1])
            .map_err(|_| release_error("matlabRelease", "cannot construct build date"))?,
        "dd-MMM-yyyy",
    )?;
    let fields = [
        (
            "Release",
            Value::from(crate::compatibility::MATLAB_COMPATIBILITY_RELEASE),
        ),
        (
            "Stage",
            Value::from(crate::compatibility::MATLAB_COMPATIBILITY_STAGE),
        ),
        (
            "Update",
            Value::Num(crate::compatibility::MATLAB_COMPATIBILITY_UPDATE as f64),
        ),
        ("Date", date),
    ];
    crate::execution::object::construct_object_from_borrowed_fields(
        runtime.as_ref(),
        RELEASE_CLASS.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
    )
}

#[runtime_builtin(
    name = "isMATLABReleaseOlderThan",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::runtime_compat"
)]
fn is_matlab_release_older_than_builtin(
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const NAME: &str = "isMATLABReleaseOlderThan";
    if !(1..=3).contains(&args.len()) {
        return Err(release_error(
            NAME,
            "expected release, optional stage and optional update",
        ));
    }
    fn text(value: &Value) -> BuiltinResult<ReleaseText<'_>> {
        ReleaseText::from_value(value).ok_or_else(|| {
            release_error(
                "isMATLABReleaseOlderThan",
                "release and stage must be text scalars",
            )
        })
    }
    let requested = text(&args[0])?
        .parse()
        .ok_or_else(|| release_error(NAME, "release must have the full form RYYYYa or RYYYYb"))?;
    let current = parse_release(crate::compatibility::MATLAB_COMPATIBILITY_RELEASE)
        .ok_or_else(|| release_error(NAME, "invalid compatibility release pin"))?;
    let stage_text = args.get(1).map(text).transpose()?;
    let stage = if stage_text
        .as_ref()
        .is_some_and(|text| text.equals("prerelease"))
    {
        0
    } else if stage_text
        .as_ref()
        .map_or(true, |text| text.equals("release"))
    {
        1
    } else {
        return Err(release_error(NAME, "stage must be release or prerelease"));
    };
    let update = match args.get(2) {
        None => 0.0,
        Some(Value::Num(value)) => *value,
        Some(Value::Int(value)) => value.to_f64(),
        Some(Value::Tensor(value)) if value.len() == 1 => {
            match value.numeric_value_at(0).expect("one numeric element") {
                runmat_value::NumericScalar::F64(value) => value,
                runmat_value::NumericScalar::F32(value) => f64::from(value),
                value => value
                    .into_int_value()
                    .expect("native integer element")
                    .to_f64(),
            }
        }
        _ => {
            return Err(release_error(
                NAME,
                "update must be a nonnegative integer numeric scalar",
            ))
        }
    };
    if !update.is_finite() || update < 0.0 || update.fract() != 0.0 {
        return Err(release_error(
            NAME,
            "update must be a nonnegative integer numeric scalar",
        ));
    }
    let current_stage = match crate::compatibility::MATLAB_COMPATIBILITY_STAGE {
        "prerelease" => 0,
        "release" => 1,
        _ => return Err(release_error(NAME, "invalid compatibility stage pin")),
    };
    Ok(Value::Bool(
        current < requested
            || (current == requested
                && (current_stage < stage
                    || (current_stage == stage
                        && (crate::compatibility::MATLAB_COMPATIBILITY_UPDATE as f64) < update))),
    ))
}

fn parse_release(value: &str) -> Option<(u16, u8)> {
    ReleaseText::Utf8(value).parse()
}

/// Borrow supported text controls; successful release comparison creates no
/// decoded text or single-element numeric workspace under a managed policy.
enum ReleaseText<'a> {
    Utf8(&'a str),
    Utf16(&'a [runmat_value::Utf16CodeUnit]),
}
impl<'a> ReleaseText<'a> {
    fn from_value(value: &'a Value) -> Option<Self> {
        match value {
            Value::String(value) => value.as_str().map(Self::Utf8),
            Value::StringArray(value) if value.data().len() == 1 => {
                value.data()[0].as_str().map(Self::Utf8)
            }
            Value::CharArray(value)
                if value.rows == 1 && value.shape().iter().skip(2).all(|extent| *extent == 1) =>
            {
                Some(Self::Utf16(value.data()))
            }
            _ => None,
        }
    }
    fn len(&self) -> usize {
        match self {
            Self::Utf8(value) => value.len(),
            Self::Utf16(value) => value.len(),
        }
    }
    fn byte(&self, index: usize) -> Option<u8> {
        match self {
            Self::Utf8(value) => value.as_bytes().get(index).copied(),
            Self::Utf16(value) => value
                .get(index)
                .and_then(|value| u8::try_from(value.raw()).ok()),
        }
    }
    fn equals(&self, ascii: &str) -> bool {
        self.len() == ascii.len()
            && ascii
                .bytes()
                .enumerate()
                .all(|(index, byte)| self.byte(index) == Some(byte))
    }
    fn parse(&self) -> Option<(u16, u8)> {
        if self.len() != 6 || self.byte(0)? != b'R' {
            return None;
        }
        let mut year = 0u16;
        for index in 1..5 {
            let byte = self.byte(index)?;
            if !byte.is_ascii_digit() {
                return None;
            }
            year = year * 10 + u16::from(byte - b'0');
        }
        let half = match self.byte(5)? {
            b'a' => 0,
            b'b' => 1,
            _ => return None,
        };
        Some((year, half))
    }
}

#[derive(Clone, Copy)]
enum CompatibilityOperation {
    Version,
    VerLessThan,
    IsDeployed,
}

impl CompatibilityOperation {
    fn descriptor(self) -> &'static BuiltinErrorDescriptor {
        match self {
            Self::Version => &VERSION_INVALID_INPUT,
            Self::VerLessThan => &VER_LESS_THAN_INVALID_INPUT,
            Self::IsDeployed => &ISDEPLOYED_INVALID_INPUT,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Version => "version",
            Self::VerLessThan => "verLessThan",
            Self::IsDeployed => "isdeployed",
        }
    }
}

#[runtime_builtin(
    name = "version",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::runtime_compat"
)]
fn version_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    if args.is_empty() {
        return Ok(Value::from(RUNMAT_VERSION));
    }
    if args.len() != 1 {
        return Err(error(
            CompatibilityOperation::Version,
            "version: expected zero or one argument",
        ));
    }
    match text_scalar(&args[0], CompatibilityOperation::Version)?
        .to_ascii_lowercase()
        .as_str()
    {
        "-release" => Ok(Value::from(
            crate::compatibility::MATLAB_COMPATIBILITY_RELEASE,
        )),
        "-description" => Ok(Value::from(format!(
            "RunMat {RUNMAT_VERSION} (MATLAB compatibility {})",
            crate::compatibility::MATLAB_COMPATIBILITY_RELEASE
        ))),
        "-java" => Ok(Value::from("")),
        other => Err(error(
            CompatibilityOperation::Version,
            format!("version: unsupported option '{other}'"),
        )),
    }
}

#[runtime_builtin(
    name = "verLessThan",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::runtime_compat"
)]
fn ver_less_than_builtin(product: Value, version: Value) -> BuiltinResult<Value> {
    let product = text_scalar(&product, CompatibilityOperation::VerLessThan)?.to_ascii_lowercase();
    let requested = text_scalar(&version, CompatibilityOperation::VerLessThan)?;
    if product != "matlab" {
        return Ok(Value::Bool(false));
    }
    Ok(Value::Bool(
        compare_versions(
            crate::compatibility::MATLAB_COMPATIBILITY_VERSION,
            &requested,
        ) < 0,
    ))
}

#[runtime_builtin(
    name = "isdeployed",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::runtime_compat"
)]
fn isdeployed_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    if !args.is_empty() {
        return Err(error(
            CompatibilityOperation::IsDeployed,
            "isdeployed: expected no input arguments",
        ));
    }
    Ok(Value::Bool(false))
}

fn text_scalar(value: &Value, operation: CompatibilityOperation) -> BuiltinResult<String> {
    match value {
        Value::String(runmat_value::StringElement::Text(text)) => Ok(text.as_str().to_owned()),
        Value::CharArray(chars) if chars.rows == 1 => {
            super::text::decode_utf16_with_error(chars.data(), || {
                error(operation, "compatibility operand is not valid UTF-16 text")
            })
        }
        Value::StringArray(array) if array.data().len() == 1 && !array.data()[0].is_missing() => {
            Ok(array.data()[0]
                .text_ref()
                .expect("checked nonmissing scalar string")
                .as_str()
                .to_owned())
        }
        _ => Err(error(
            operation,
            "runtime compatibility helper: expected text scalar",
        )),
    }
}

fn compare_versions(left: &str, right: &str) -> i8 {
    let left_parts = version_parts(left);
    let right_parts = version_parts(right);
    let len = left_parts.len().max(right_parts.len());
    for idx in 0..len {
        let l = *left_parts.get(idx).unwrap_or(&0);
        let r = *right_parts.get(idx).unwrap_or(&0);
        if l < r {
            return -1;
        }
        if l > r {
            return 1;
        }
    }
    0
}

fn version_parts(value: &str) -> Vec<u64> {
    value
        .split(|ch: char| !ch.is_ascii_digit())
        .filter(|part| !part.is_empty())
        .map(|part| part.parse::<u64>().unwrap_or(0))
        .collect()
}

fn error(operation: CompatibilityOperation, message: impl Into<String>) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(operation.name());
    if let Some(identifier) = operation.descriptor().identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::common::test_support::builtin_arguments;
    use futures::executor::block_on;

    struct Finite(crate::context::host_effect::ManagedHostEffectLedger);
    impl crate::context::RuntimeParallelService for Finite {
        fn supports(&self, _: crate::context::ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> crate::context::RuntimeParallelResources {
            let snapshot = self.0.snapshot();
            crate::context::RuntimeParallelResources {
                memory_available_bytes: Some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..Default::default()
            }
        }
        fn managed_host_effect_ledger(
            &self,
        ) -> Option<crate::context::host_effect::ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }

    #[test]
    fn release_object_refuses_unowned_finite_properties_and_preserves_cancel_origin() {
        use crate::context::{
            host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeServicePorts,
        };
        use std::rc::Rc;
        let ledger = ManagedHostEffectLedger::new(1024 * 1024);
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
                );
        let error = block_on(matlab_release_builtin(
            Some(runtime),
            builtin_arguments(vec![]),
        ))
        .unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:Placement:InsufficientResourceEvidence")
        );
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        assert_eq!(ledger.snapshot().peak_reserved_bytes, 0);
        let cancellation = runmat_execution::cancellation::CancellationSource::new();
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_cancellation_token(cancellation.token());
        runtime.set_error_namespace("ReleaseScope");
        cancellation.cancel(runmat_execution::CancellationReason::User);
        let error = block_on(matlab_release_builtin(
            Some(runtime),
            builtin_arguments(vec![]),
        ))
        .unwrap_err();
        assert_eq!(error.identifier(), Some("ReleaseScope:Cancelled"));
        assert!(crate::runtime_error::error_has_control_cancellation_origin(
            &error
        ));
    }

    #[test]
    fn release_object_has_read_only_typed_properties_and_unknown_date() {
        let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let _activation = runtime.enter();
        let output = block_on(matlab_release_builtin(
            Some(runtime.clone()),
            builtin_arguments(vec![]),
        ))
        .unwrap();
        let Value::Object(object) = &*output else {
            panic!("release value object")
        };
        assert!(object.is_class(RELEASE_CLASS));
        assert_eq!(
            object.property("Release"),
            Some(&Value::from(
                crate::compatibility::MATLAB_COMPATIBILITY_RELEASE
            ))
        );
        assert_eq!(object.property("Stage"), Some(&Value::from("release")));
        assert_eq!(object.property("Update"), Some(&Value::Num(0.0)));
        let date = object.property("Date").unwrap();
        assert!(crate::builtins::datetime::is_datetime_object(date));
        let serials = crate::builtins::datetime::serials_from_datetime_value(date).unwrap();
        assert_eq!(serials.len(), 1);
        assert!(serials.materialize_f64()[0].is_nan());
        let class = crate::class_registry::get_class(&"matlabRelease".into()).unwrap();
        for name in ["Release", "Stage", "Update", "Date"] {
            assert_eq!(
                class.properties[name].get_access,
                runmat_types::MemberAccess::Public
            );
            assert_eq!(
                class.properties[name].set_access,
                runmat_types::MemberAccess::Private
            );
        }
        assert!(block_on(matlab_release_builtin(
            Some(runtime.clone()),
            builtin_arguments(vec![Value::Num(1.0)])
        ))
        .is_err());
    }

    #[test]
    fn release_comparison_orders_release_stage_and_update() {
        for (args, expected) in [
            (vec![Value::from("R2025b")], false),
            (vec![Value::from("R2026a")], false),
            (vec![Value::from("R2026b")], true),
            (
                vec![Value::from("R2026a"), Value::from("prerelease")],
                false,
            ),
            (
                vec![
                    Value::from("R2026a"),
                    Value::from("release"),
                    Value::Num(1.0),
                ],
                true,
            ),
            (
                vec![
                    Value::from("R2026a"),
                    Value::from("release"),
                    Value::Int(runmat_value::IntValue::U64(u64::MAX)),
                ],
                true,
            ),
            (vec![Value::from("R2026b"), Value::from("prerelease")], true),
        ] {
            assert_eq!(
                is_matlab_release_older_than_builtin(builtin_arguments(args)).unwrap(),
                Value::Bool(expected)
            );
        }
    }

    #[test]
    fn managed_release_comparison_borrows_text_and_scalar_numeric_controls() {
        use crate::context::{
            host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeServicePorts,
        };
        use runmat_value::{CharArray, IntegerStorage, Tensor};
        use std::rc::Rc;
        let ledger = ManagedHostEffectLedger::new(1024 * 1024);
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(
                    RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
                );
        for characters in [false, true] {
            for update in [
                Value::Tensor(Tensor::from_f32(vec![1.0], vec![1, 1]).unwrap()),
                Value::Tensor(
                    Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]).unwrap(),
                ),
            ] {
                let release = if characters {
                    Value::CharArray(CharArray::new_row("R2026a"))
                } else {
                    Value::from("R2026a")
                };
                let stage = if characters {
                    Value::CharArray(CharArray::new_row("release"))
                } else {
                    Value::from("release")
                };
                let arguments = builtin_arguments(vec![release, stage, update]);
                let _active = runtime.enter();
                let result = is_matlab_release_older_than_builtin(arguments).unwrap();
                assert_eq!(result, Value::Bool(true));
                assert_eq!(ledger.snapshot().peak_reserved_bytes, 0);
            }
        }
    }

    #[test]
    fn release_comparison_rejects_malformed_controls_with_its_own_error() {
        for args in [
            vec![],
            vec![Value::from("2026a")],
            vec![Value::from("R26a")],
            vec![Value::from("r2026a")],
            vec![Value::from("R2026c")],
            vec![Value::CharArray(
                runmat_value::CharArray::from_unicode_scalars_with_shape(
                    "R2026a".chars().collect(),
                    vec![1, 2, 3],
                )
                .unwrap(),
            )],
            vec![Value::from("R2026a"), Value::from("beta")],
            vec![
                Value::from("R2026a"),
                Value::from("release"),
                Value::Bool(true),
            ],
            vec![
                Value::from("R2026a"),
                Value::from("release"),
                Value::Num(-1.0),
            ],
            vec![
                Value::from("R2026a"),
                Value::from("release"),
                Value::Num(0.5),
            ],
            vec![
                Value::from("R2026a"),
                Value::from("release"),
                Value::Num(f64::INFINITY),
            ],
        ] {
            let error = is_matlab_release_older_than_builtin(builtin_arguments(args)).unwrap_err();
            assert_eq!(
                error.identifier(),
                Some("RunMat:isMATLABReleaseOlderThan:InvalidArgument")
            );
        }
    }

    #[test]
    fn version_options_return_text() {
        assert!(matches!(
            version_builtin(crate::builtins::common::test_support::builtin_arguments(
                Vec::new()
            ))
            .unwrap(),
            Value::String(_)
        ));
        assert_eq!(
            version_builtin(crate::builtins::common::test_support::builtin_arguments(
                vec![Value::from("-release")]
            ))
            .unwrap(),
            Value::from(crate::compatibility::MATLAB_COMPATIBILITY_RELEASE)
        );
    }

    #[test]
    fn deployed_and_version_comparison_are_stable() {
        assert_eq!(
            isdeployed_builtin(crate::builtins::common::test_support::builtin_arguments(
                Vec::new()
            ))
            .unwrap(),
            Value::Bool(false)
        );
        assert_eq!(
            ver_less_than_builtin(Value::from("matlab"), Value::from("99.0")).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            ver_less_than_builtin(
                Value::from("matlab"),
                Value::from(crate::compatibility::MATLAB_COMPATIBILITY_VERSION),
            )
            .unwrap(),
            Value::Bool(false)
        );
        assert_eq!(
            ver_less_than_builtin(Value::from("simulink"), Value::from("99.0")).unwrap(),
            Value::Bool(false)
        );
    }

    #[test]
    fn runtime_version_controls_reject_integer_aliases() {
        assert!(
            version_builtin(crate::builtins::common::test_support::builtin_arguments(
                vec![Value::Int(runmat_value::IntValue::I32(1))]
            ))
            .is_err()
        );
        assert!(ver_less_than_builtin(
            Value::Int(runmat_value::IntValue::I32(1)),
            Value::from(crate::compatibility::MATLAB_COMPATIBILITY_VERSION),
        )
        .is_err());
        assert!(ver_less_than_builtin(
            Value::from("matlab"),
            Value::Int(runmat_value::IntValue::I32(1)),
        )
        .is_err());
    }

    #[test]
    fn public_compatibility_forms_preserve_error_owner() {
        let version = version_builtin(crate::builtins::common::test_support::builtin_arguments(
            vec![Value::Num(1.0)],
        ))
        .unwrap_err();
        let comparison = ver_less_than_builtin(Value::Bool(true), Value::from("1.0")).unwrap_err();
        let deployed = isdeployed_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Bool(true)]),
        )
        .unwrap_err();
        for error in [version, comparison, deployed] {
            assert_eq!(
                error.identifier(),
                Some("RunMat:runtimeCompat:InvalidInput")
            );
        }
    }
}
