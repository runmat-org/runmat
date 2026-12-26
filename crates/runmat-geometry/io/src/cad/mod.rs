//! CAD interop namespace (locked placement).

mod completeness;
mod step;

pub(crate) use completeness::{
    check_iges_end, check_step_data, file_name, step_outline, StepEnd, StepOutline,
};
pub(crate) use step::{parse_step_summary, StepImportSummary};

/// Marker type for CAD interop pipeline activation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CadInteropModule;
