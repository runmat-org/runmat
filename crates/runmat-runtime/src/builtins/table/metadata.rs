use runmat_builtins::TABLE_ERRORS;

/// Canonical variable payload slot for identity-preserving table transforms.
pub(crate) const TABLE_VARIABLES_PROPERTY: &str = super::prelude::TABLE_VARIABLES_FIELD;

pub(crate) use super::containers::append_categorical_category;
pub(crate) use super::containers::clip_categorical;
pub(crate) use super::containers::extend_regular_row_times;
pub(crate) use super::containers::restore_categorical_mat;
pub(crate) use super::containers::{categorical_bin_column, categorical_bin_column_with_shape};
pub(crate) use super::object::clip_tabular;
pub(crate) use super::object::extend_default_row_names;
pub(crate) use super::object::table_replace_observations_owned;
pub(crate) use super::object::table_select_observations_owned;
pub(crate) use super::object::validate_persisted_tabular_geometry;
#[cfg(test)]
pub(crate) use super::object::validate_tabular_geometry;

use runmat_builtins::{
    BuiltinCompletionPolicy, BuiltinDescriptor, BuiltinErrorDescriptor, BuiltinOutputMode,
    BuiltinParamArity, BuiltinParamDescriptor, BuiltinParamType, BuiltinSignatureDescriptor,
};
pub use runmat_builtins::{DICTIONARY_DESCRIPTOR, TABLE_DESCRIPTOR};
pub use runmat_builtins::{PARQUETINFO_DESCRIPTOR, PARQUETREAD_DESCRIPTOR};
pub(super) use runmat_builtins::{
    TABLE_ERROR_INVALID_ARGUMENT, TABLE_ERROR_INVALID_INDEX, TABLE_ERROR_INVALID_VARIABLE,
    TABLE_ERROR_IO, TABLE_ERROR_UNSUPPORTED_FILE,
};

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::{build_runtime_error, RuntimeError};

pub(crate) use super::containers::DurationSummaryAxis;
use super::TABLE_CLASS;

/// Obtain row-axis metadata through the same read-only timetable authority.
pub(crate) async fn timetable_duration_summary_axis(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &runmat_value::ObjectInstance,
) -> crate::BuiltinResult<DurationSummaryAxis> {
    super::containers::prepare_duration_summary_axis(runtime, object).await
}

/// Read the canonical immutable Properties generation for metadata consumers.
/// Defaults and legacy aliases remain owned by the table property reader.
pub(crate) fn table_summary_properties(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &runmat_value::ObjectInstance,
) -> crate::BuiltinResult<runmat_value::StructValue> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "summary",
        "legacy table property defaults require an unrestricted workspace",
    )?;
    super::object::table_public_properties(object)
}

/// The table ABI owns one public `Properties` member. Variables, row labels
/// and the internal compatibility slots are not independent object properties.
pub(crate) fn scalar_display_property(
    value: &runmat_value::Value,
) -> crate::BuiltinResult<Option<(&'static str, &runmat_value::Value)>> {
    let Some(object) = super::object::table_object(value) else {
        return Ok(None);
    };
    if object.deferred_tall().is_some()
        || object.has_native_payload()
        || object.selected_class().is_some()
        || super::object::table_variables_ref(object)?
            .is_none_or(|variables| variables.fields.len() != 1)
        || super::object::table_height(object)? != 1
    {
        return Ok(None);
    }
    Ok(match super::object::stored_table_properties(object) {
        Some(properties @ runmat_value::Value::Struct(_)) => {
            Some((super::prelude::PROPERTIES_MEMBER, properties))
        }
        _ => None,
    })
}

use runmat_builtins::TABLE_IMPORT_ANY_OUTPUT as ANY_OUTPUT;
const VALUE_AND_ARGS_INPUTS: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "A",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Input value.",
    },
    BuiltinParamDescriptor {
        name: "args",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Name-value options or conversion arguments.",
    },
];
const ARRAY_DATASTORE_OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "arrds",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "ArrayDatastore object retaining the in-memory data and read properties.",
}];
const ARRAY_DATASTORE_INPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "A",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "In-memory array managed by the datastore.",
}];
const ARRAY_DATASTORE_INPUTS_NAME_VALUE: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "A",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "In-memory array managed by the datastore.",
    },
    BuiltinParamDescriptor {
        name: "nameValuePairs",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "ReadSize, IterationDimension, or OutputType options.",
    },
];
const VARIADIC_INPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "args",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Input values and name-value options.",
}];

const ARRAY_DATASTORE_SIGNATURES: [BuiltinSignatureDescriptor; 2] = [
    BuiltinSignatureDescriptor {
        label: "arrds = arrayDatastore(A)",
        inputs: &ARRAY_DATASTORE_INPUT,
        outputs: &ARRAY_DATASTORE_OUTPUT,
    },
    BuiltinSignatureDescriptor {
        label: "arrds = arrayDatastore(A, nameValuePairs...)",
        inputs: &ARRAY_DATASTORE_INPUTS_NAME_VALUE,
        outputs: &ARRAY_DATASTORE_OUTPUT,
    },
];
const COMPAT_VALUE_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "B = tabularBuiltin(A, ...)",
    inputs: &VALUE_AND_ARGS_INPUTS,
    outputs: &ANY_OUTPUT,
}];
const COMPAT_VARIADIC_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "B = tabularBuiltin(args...)",
    inputs: &VARIADIC_INPUTS,
    outputs: &ANY_OUTPUT,
}];

pub use runmat_builtins::DETECT_IMPORT_OPTIONS_DESCRIPTOR;
pub use runmat_builtins::READTABLE_DESCRIPTOR;
pub use runmat_builtins::SPREADSHEET_IMPORT_OPTIONS_DESCRIPTOR;
pub const ARRAY_DATASTORE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &ARRAY_DATASTORE_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &TABLE_ERRORS,
};
pub const TABLE_COMPAT_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &COMPAT_VALUE_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &TABLE_ERRORS,
};
pub const TABLE_VARIADIC_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &COMPAT_VARIADIC_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &TABLE_ERRORS,
};

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::table")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "table",
    op_kind: GpuOpKind::Custom("table"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Tables are host containers. GPU variables are gathered when tabular algorithms need row-wise access.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::table")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "table",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "Tables are structured host containers and are not fusion operands.",
};

pub(super) fn table_error(
    error: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(TABLE_CLASS);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

pub(super) fn table_error_with_source<E>(
    error: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
    source: E,
) -> RuntimeError
where
    E: crate::runtime_error::RuntimeErrorSourceBound,
{
    let mut builder = build_runtime_error(message)
        .with_builtin(TABLE_CLASS)
        .with_source(source);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

pub(super) fn invalid_argument(message: impl Into<String>) -> RuntimeError {
    table_error(&TABLE_ERROR_INVALID_ARGUMENT, message)
}

pub(super) fn invalid_index(message: impl Into<String>) -> RuntimeError {
    table_error(&TABLE_ERROR_INVALID_INDEX, message)
}

pub(super) fn invalid_variable(message: impl Into<String>) -> RuntimeError {
    table_error(&TABLE_ERROR_INVALID_VARIABLE, message)
}

pub(super) fn map_control_flow(mut err: RuntimeError) -> RuntimeError {
    // Gather/control errors already have their owning typed identity/category.
    // Adding table context must not turn cancellation or admission into an
    // ordinary semantic error or grant an operational retry.
    err.gpu_gather_retry = crate::GpuGatherRetry::Never;
    err
}

pub(crate) fn restore_mat_properties(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &mut runmat_value::ObjectInstance,
    updates: Vec<(String, runmat_value::Value)>,
) -> crate::BuiltinResult<()> {
    use super::object::{apply_properties, replace_struct_fields, table_public_properties};
    let base = table_public_properties(object)?;
    let updates = updates
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect::<Vec<_>>();
    let (properties, _roots) = replace_struct_fields(runtime, &base, &updates)?;
    apply_properties(runtime, object, properties)
}
