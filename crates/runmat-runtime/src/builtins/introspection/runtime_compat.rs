//! MATLAB runtime/version compatibility helpers.

use runmat_builtins::{
    BuiltinErrorDescriptor, ISDEPLOYED_INVALID_INPUT, IS_MATLAB_RELEASE_OLDER_THAN_DESCRIPTOR,
    IS_MATLAB_RELEASE_OLDER_THAN_TOO_MANY_OUTPUTS, MATLAB_RELEASE_DESCRIPTOR,
    MATLAB_RELEASE_TOO_MANY_OUTPUTS, VERSION_INVALID_INPUT, VER_LESS_THAN_INVALID_INPUT,
};
use runmat_macros::runtime_builtin;
use runmat_value::{NumericScalar, Value};
use std::cmp::Ordering;

use crate::context::host_allocation::{
    host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
};
use crate::context::RuntimeContext;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const RUNMAT_VERSION: &str = env!("CARGO_PKG_VERSION");

const RELEASE_CLASS: runmat_types::StaticClassIdentity = runmat_types::standard::MATLAB_RELEASE;
const RELEASE_LAYOUT: crate::execution::object::ObjectNativeInitialization<'static> =
    crate::execution::object::ObjectNativeInitialization::BootstrappedValueClass(
        runmat_value::BootstrappedValueClass::MatlabRelease,
    );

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
    crate::output_count::validate_bounded_outputs_in(
        &MATLAB_RELEASE_DESCRIPTOR,
        &MATLAB_RELEASE_TOO_MANY_OUTPUTS,
        "matlabRelease",
        runtime.as_ref(),
    )?;
    if !args.is_empty() {
        return Err(release_error("matlabRelease", "expected no inputs"));
    }
    let (year, month, day) = crate::compatibility::MATLAB_COMPATIBILITY_BUILD_DATE;
    if let Some(runtime) = runtime.as_ref() {
        let _scope = runtime.enter();
        return publish_current_release_in_context(runtime, release_date_serial(year, month, day)?);
    }
    crate::context::host_allocation::require_unbounded_workspace(
        None,
        "matlabRelease",
        "a finite workspace requires the selected Runtime context",
    )?;
    ensure_matlab_release_class_registered();
    let date = release_date(None, year, month, day)?;
    publish_release(
        None,
        Value::from(crate::compatibility::MATLAB_COMPATIBILITY_RELEASE),
        Value::from(crate::compatibility::MATLAB_COMPATIBILITY_STAGE),
        f64::from(crate::compatibility::MATLAB_COMPATIBILITY_UPDATE),
        date,
    )
}

fn release_date(
    runtime: Option<&crate::context::RuntimeContext>,
    year: i32,
    month: u32,
    day: u32,
) -> BuiltinResult<Value> {
    let serial = release_date_serial(year, month, day)?;
    crate::builtins::datetime::datetime_object_from_serial_tensor(
        runtime,
        runmat_value::Tensor::new(vec![serial], vec![1, 1])
            .map_err(|_| release_error("matlabRelease", "cannot construct build date"))?,
        "dd-MMM-yyyy",
    )
}

fn release_date_serial(year: i32, month: u32, day: u32) -> BuiltinResult<f64> {
    let midnight = chrono::NaiveDate::from_ymd_opt(year, month, day)
        .and_then(|date| date.and_hms_opt(0, 0, 0))
        .ok_or_else(|| release_error("matlabRelease", "cannot construct build date"))?;
    Ok(crate::builtins::datetime::datenum_from_naive(midnight))
}

fn publish_current_release_in_context(
    runtime: &RuntimeContext,
    date_serial: f64,
) -> BuiltinResult<crate::execution::RootedValue> {
    use crate::call::argument_text::copy_parts_captured;

    let allocation = |source| {
        host_allocation_runtime_error(
            Some(runtime),
            "RunMat:matlabRelease:AllocationFailed",
            "matlabRelease: could not allocate the compatibility result",
            source,
        )
    };
    let captured = CapturedHostAllocation::capture(runtime).map_err(allocation)?;
    let revisions = crate::class_registry::standard_release_object_revisions(runtime)
        .ok_or_else(|| allocation(HostAllocationError::StaleAuthority))?;
    let release = copy_parts_captured(
        &[crate::compatibility::MATLAB_COMPATIBILITY_RELEASE],
        runtime,
        &captured,
    )?;
    let stage = copy_parts_captured(
        &[crate::compatibility::MATLAB_COMPATIBILITY_STAGE],
        runtime,
        &captured,
    )?;
    let date = crate::builtins::datetime::datetime_object_from_captured_scalar(
        runtime,
        &captured,
        date_serial,
        "dd-MMM-yyyy",
    )?;
    let fields = [
        ("Release", Value::String(release.into())),
        ("Stage", Value::String(stage.into())),
        (
            "Update",
            Value::Num(f64::from(crate::compatibility::MATLAB_COMPATIBILITY_UPDATE)),
        ),
        ("Date", date.value().clone()),
    ];
    let output = crate::execution::object::construct_object_with_metadata_in_captured_context(
        runtime,
        &captured,
        RELEASE_CLASS.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
        None,
        Some(RELEASE_LAYOUT),
    )?;
    if crate::class_registry::standard_release_object_revisions(runtime) != Some(revisions) {
        return Err(allocation(HostAllocationError::StaleAuthority));
    }
    captured.check(runtime).map_err(allocation)?;
    Ok(output)
}

pub(crate) fn ensure_matlab_release_class_registered() {
    crate::class_registry::ensure_matlab_release_registered();
}

fn publish_release(
    runtime: Option<&crate::context::RuntimeContext>,
    release: Value,
    stage: Value,
    update: f64,
    date: Value,
) -> BuiltinResult<crate::execution::RootedValue> {
    let fields = [
        ("Release", release),
        ("Stage", stage),
        ("Update", Value::Num(update)),
        ("Date", date),
    ];
    crate::execution::object::construct_object_from_fields_with_native(
        runtime,
        RELEASE_CLASS.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
        Some(RELEASE_LAYOUT),
    )
}

pub(crate) fn restore_matlab_release_mat(
    runtime: Option<&crate::context::RuntimeContext>,
    fields: &runmat_value::StructValue,
) -> BuiltinResult<crate::execution::RootedValue> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "load",
        "matlabRelease MAT restoration requires owned release fields",
    )?;
    let invalid = || release_error("matlabRelease", "invalid saved release properties");
    if fields.fields.len() != runmat_types::standard::MATLAB_RELEASE_MEMBERS.len() {
        return Err(invalid());
    }
    let (year, half) = fields
        .fields
        .get("Release")
        .and_then(ReleaseText::from_value)
        .and_then(|name| name.parse())
        .ok_or_else(invalid)?;
    let stage = fields
        .fields
        .get("Stage")
        .and_then(ReleaseText::from_value)
        .and_then(|text| ReleaseStage::parse(&text))
        .ok_or_else(invalid)?;
    let update = match fields.fields.get("Update") {
        Some(Value::Num(number))
            if (0.0..=f64::from(u32::MAX)).contains(number) && number.fract() == 0.0 =>
        {
            *number
        }
        _ => return Err(invalid()),
    };
    let date = fields
        .fields
        .get("Date")
        .filter(|value| crate::builtins::datetime::is_datetime_object(value))
        .ok_or_else(invalid)?;
    if !crate::builtins::common::shape::value_dimensions_borrowed(date)?
        .iter()
        .all(|extent| *extent == 1)
    {
        return Err(invalid());
    }
    let half = if half == 0 { 'a' } else { 'b' };
    publish_release(
        runtime,
        Value::from(format!("R{year:04}{half}")),
        Value::from(stage.as_str()),
        update,
        date.clone(),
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
    crate::output_count::validate_fixed_outputs(
        &IS_MATLAB_RELEASE_OLDER_THAN_DESCRIPTOR,
        &IS_MATLAB_RELEASE_OLDER_THAN_TOO_MANY_OUTPUTS,
        NAME,
    )?;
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
    let stage = args
        .get(1)
        .map(|value| {
            ReleaseStage::parse(&text(value)?)
                .ok_or_else(|| release_error(NAME, "stage must be release or prerelease"))
        })
        .transpose()?;
    let update_order = args
        .get(2)
        .map(|value| {
            compare_update(crate::compatibility::MATLAB_COMPATIBILITY_UPDATE, value).ok_or_else(
                || release_error(NAME, "update must be a nonnegative integer numeric scalar"),
            )
        })
        .transpose()?
        .unwrap_or(Ordering::Equal);
    let current_stage = ReleaseStage::parse(&ReleaseText::Utf8(
        crate::compatibility::MATLAB_COMPATIBILITY_STAGE,
    ))
    .ok_or_else(|| release_error(NAME, "invalid compatibility stage pin"))?;
    // The supplied form selects the comparison depth. A release-only call
    // never compares stages; a release-and-stage call never compares updates.
    let stage_order = stage.map_or(Ordering::Equal, |stage| current_stage.cmp(&stage));
    Ok(Value::Bool(
        current
            .cmp(&requested)
            .then(stage_order)
            .then(update_order)
            .is_lt(),
    ))
}

fn compare_update(current: u32, requested: &Value) -> Option<Ordering> {
    let requested = match requested {
        Value::Num(value) => NumericScalar::F64(*value),
        Value::Int(value) => return Some(u64::from(current).cmp(&value.try_to_u64()?)),
        Value::Tensor(value) if value.len() == 1 => value.numeric_value_at(0)?,
        Value::SparseTensor(value)
            if value.rows == 1 && value.cols == 1 && !value.is_complex() && !value.is_logical() =>
        {
            value.numeric_value_at(0).unwrap_or(NumericScalar::F64(0.0))
        }
        _ => return None,
    };
    let float = match requested {
        NumericScalar::F64(value) => value,
        NumericScalar::F32(value) => f64::from(value),
        integer => return Some(u64::from(current).cmp(&integer.into_int_value()?.try_to_u64()?)),
    };
    if !float.is_finite() || float < 0.0 || float.fract() != 0.0 {
        return None;
    }
    f64::from(current).partial_cmp(&float)
}

fn parse_release(value: &str) -> Option<(u16, u8)> {
    ReleaseText::Utf8(value).parse()
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ReleaseStage {
    Prerelease,
    Release,
}

impl ReleaseStage {
    fn as_str(self) -> &'static str {
        match self {
            Self::Prerelease => "prerelease",
            Self::Release => "release",
        }
    }

    fn parse(text: &ReleaseText<'_>) -> Option<Self> {
        [Self::Prerelease, Self::Release]
            .into_iter()
            .find(|stage| text.equals(stage.as_str()))
    }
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
    name = "ver",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::runtime_compat"
)]
fn ver_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let invalid = || {
        release_error(
            "ver",
            "expected zero inputs or a product name and at most one output",
        )
    };
    if args.len() > 1 || crate::output_count::current_output_count().is_some_and(|n| n > 1) {
        return Err(invalid());
    }
    let product = args
        .first()
        .map(|v| {
            crate::builtins::common::validation::value_text_scalar_string(v).ok_or_else(invalid)
        })
        .transpose()?;
    let installed = product.is_none_or(|name| name.eq_ignore_ascii_case("runmat"));
    let names = ["Name", "Version", "Release", "Date"];
    let mut records = Vec::new();
    if installed {
        let mut row = runmat_value::UnboundedStructValueBuilder::new();
        for (name, value) in names.into_iter().zip(["RunMat", RUNMAT_VERSION, "", ""]) {
            row.insert(
                name,
                Value::CharArray(runmat_value::CharArray::literal(value)),
            );
        }
        records.push(row.finish());
    }
    runmat_value::StructArray::normalize(
        names.into_iter().map(String::from).collect(),
        records,
        vec![usize::from(installed), 1],
    )
    .map_err(|e| release_error("ver", &e))
}

#[runtime_builtin(
    name = "license",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::runtime_compat"
)]
fn license_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    use crate::builtins::common::validation::value_text_scalar_string;
    if args.len() != 2
        || !value_text_scalar_string(&args[0]).is_some_and(|op| op.eq_ignore_ascii_case("test"))
        || value_text_scalar_string(&args[1]).is_none_or(|s| s.is_empty())
        || crate::output_count::current_output_count().is_some_and(|n| n > 1)
    {
        return Err(release_error(
            "license",
            "expected 'test' and a feature name",
        ));
    }
    // The standalone runtime has no licensed MATLAB feature provider.
    Ok(Value::Bool(false))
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
            "RunMat {RUNMAT_VERSION} (MATLAB compatibility target {})",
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

fn platform_predicate(
    name: &str,
    args: crate::call::BuiltinArguments,
    value: bool,
) -> BuiltinResult<Value> {
    if !args.is_empty() {
        return Err(
            build_runtime_error(format!("{name}: expected no input arguments"))
                .with_builtin(name)
                .with_identifier("RunMat:runtimeCompat:InvalidInput")
                .build(),
        );
    }
    Ok(Value::Bool(value))
}

#[runtime_builtin(
    name = "ispc",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::runtime_compat"
)]
fn ispc_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    platform_predicate("ispc", args, cfg!(windows))
}

#[runtime_builtin(
    name = "ismac",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::runtime_compat"
)]
fn ismac_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    platform_predicate("ismac", args, cfg!(target_os = "macos"))
}

#[runtime_builtin(
    name = "isunix",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::runtime_compat"
)]
fn isunix_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    platform_predicate("isunix", args, cfg!(unix))
}

#[runtime_builtin(
    name = "computer",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::runtime_compat"
)]
fn computer_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let invalid = || release_error("computer", "expected no inputs or 'arch' with one output");
    let (platform, arch) = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => ("PCWIN64", "win64"),
        ("linux", "x86_64") => ("GLNXA64", "glnxa64"),
        ("macos", "aarch64") => ("MACA64", "maca64"),
        ("macos", "x86_64") => ("MACI64", "maci64"),
        (_, arch) => (arch, arch),
    };
    let chars = |s| Value::CharArray(runmat_value::CharArray::new_row(s));
    let count = crate::output_count::current_output_count();
    if !args.is_empty() {
        if args.len() != 1
            || count.is_some_and(|n| n > 1)
            || !text_scalar(&args[0], CompatibilityOperation::Version)
                .map_err(|_| invalid())?
                .eq_ignore_ascii_case("arch")
        {
            return Err(invalid());
        }
        return Ok(chars(arch));
    }
    let count = count.unwrap_or(3);
    if count > 3 {
        return Err(invalid());
    }
    let limit = ((1u64 << 48) - 1).min(isize::MAX as u64);
    Ok(crate::output_count::output_list_with_padding(
        count,
        vec![
            chars(platform),
            Value::Num(limit as f64),
            chars(if cfg!(target_endian = "little") {
                "L"
            } else {
                "B"
            }),
        ],
    ))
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

fn installation_query(name: &str, args: &crate::call::BuiltinArguments) -> BuiltinResult<String> {
    crate::builtins::common::env::require_read()?;
    if args.len() == 1 && crate::output_count::current_output_count().is_none_or(|n| n <= 1) {
        if let Some(text) = crate::builtins::common::validation::value_text_scalar_string(&args[0])
        {
            if !text.is_empty() && !text.contains('\0') {
                return Ok(text);
            }
        }
    }
    Err(release_error(
        name,
        "expected one nonempty text scalar and at most one output",
    ))
}

fn installation_root() -> BuiltinResult<std::path::PathBuf> {
    let path = crate::builtins::io::repl_fs::installation_path::root();
    if path.is_absolute() {
        return Ok(path);
    }
    runmat_filesystem::current_dir()
        .map(|cwd| cwd.join(path))
        .map_err(|e| release_error("matlabroot", &e.to_string()))
}

#[runtime_builtin(
    name = "toolboxdir",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::runtime_compat"
)]
fn toolboxdir_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let name = installation_query("toolboxdir", &args)?;
    if matches!(name.as_str(), "." | "..") || name.contains(['/', '\\', ':']) {
        return Err(release_error(
            "toolboxdir",
            "expected a toolbox name without path components",
        ));
    }
    let path = installation_root()?.join("toolbox").join(name);
    Ok(Value::CharArray(runmat_value::CharArray::new_row(
        &path.to_string_lossy(),
    )))
}

#[runtime_builtin(
    name = "docroot",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::runtime_compat"
)]
fn docroot_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    crate::builtins::common::env::require_read()?;
    let context = crate::context::legacy::active();
    let root = if args.is_empty() {
        if crate::output_count::current_output_count().is_some_and(|n| n > 1) {
            return Err(release_error("docroot", "expected at most one output"));
        }
        match context.and_then(|ctx| ctx.documentation_root()) {
            Some(root) => root,
            None => installation_root()?
                .join("help")
                .to_string_lossy()
                .into_owned(),
        }
    } else {
        let root = installation_query("docroot", &args)?;
        if !std::path::Path::new(&root).is_absolute() {
            return Err(release_error(
                "docroot",
                "expected an absolute documentation path",
            ));
        }
        context
            .ok_or_else(|| {
                release_error("docroot", "setting a documentation path requires a session")
            })?
            .set_documentation_root(root.clone());
        root
    };
    Ok(Value::CharArray(runmat_value::CharArray::new_row(&root)))
}

#[runtime_builtin(
    name = "feature",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::runtime_compat"
)]
fn feature_builtin(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let key = installation_query("feature", &args)?;
    match key.to_ascii_lowercase().as_str() {
        #[cfg(not(target_arch = "wasm32"))]
        "getpid" => Ok(Value::Num(f64::from(std::process::id()))),
        "numcores" => std::thread::available_parallelism()
            .map(|n| Value::Num(n.get() as f64))
            .map_err(|e| release_error("feature", &e.to_string())),
        _ => Err(release_error("feature", "unsupported host query")),
    }
}

#[cfg(test)]
mod tests;
