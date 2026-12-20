mod builtins;
mod display;
mod error;
mod metadata;
mod model;
mod prelude;
mod text;

pub(crate) use display::DurationTextView;
pub use display::{
    duration_char_array, duration_display_text, duration_string_array, duration_summary,
};
use error::*;
use metadata::*;
pub(crate) use metadata::{FixedDurationUnit, DEFAULT_DURATION_FORMAT};
pub use model::is_duration_object;
use model::*;
pub(crate) use model::{
    duration_format_from_value, duration_host_component, duration_object_from_captured_days,
    duration_object_from_days_tensor, duration_tensor_from_duration_value,
    duration_with_host_component, scale_duration, validate_duration_format,
};
use prelude::*;
use runmat_builtins::DurationErrorKind;
pub use runmat_builtins::{
    DURATION_BINARY_DESCRIPTOR, DURATION_DESCRIPTOR, DURATION_INTEGER_CAPABILITIES,
    DURATION_SUBSASGN_DESCRIPTOR, DURATION_SUBSREF_DESCRIPTOR,
};
use runmat_builtins::{DURATION_GPU_INPUT_EXTENSION, DURATION_SHORT_COMPONENT_EXTENSION};

#[cfg(test)]
mod tests;

#[cfg(target_arch = "wasm32")]
pub(crate) use builtins::{
    __runmat_wasm_register_builtin_days_builtin, __runmat_wasm_register_builtin_duration_builtin,
    __runmat_wasm_register_builtin_duration_eq, __runmat_wasm_register_builtin_duration_ge,
    __runmat_wasm_register_builtin_duration_gt, __runmat_wasm_register_builtin_duration_le,
    __runmat_wasm_register_builtin_duration_lt, __runmat_wasm_register_builtin_duration_minus,
    __runmat_wasm_register_builtin_duration_ne, __runmat_wasm_register_builtin_duration_plus,
    __runmat_wasm_register_builtin_duration_subsasgn,
    __runmat_wasm_register_builtin_duration_subsref, __runmat_wasm_register_builtin_hours_builtin,
    __runmat_wasm_register_builtin_isduration_builtin,
    __runmat_wasm_register_builtin_milliseconds_builtin,
    __runmat_wasm_register_builtin_minutes_builtin, __runmat_wasm_register_builtin_seconds_builtin,
    __runmat_wasm_register_builtin_years_builtin,
};
