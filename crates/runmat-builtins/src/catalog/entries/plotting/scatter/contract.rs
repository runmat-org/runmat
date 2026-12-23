mod integers;
mod parameters_output_handle;
mod parameters_inputs_ax_x_y_s;
mod signatures;
mod errors;
mod descriptor;

pub use descriptor::SCATTER_DESCRIPTOR;
pub use errors::{SCATTER_ERROR_INTERNAL, SCATTER_ERROR_INVALID_ARGUMENT};
pub use integers::SCATTER_INTEGER_CAPABILITIES;

pub const SWARMCHART_DESCRIPTOR: crate::BuiltinDescriptor = crate::BuiltinDescriptor {
    signatures: &signatures::SWARM_SIGNATURES,
    ..SCATTER_DESCRIPTOR
};

pub const BUBBLECHART_DESCRIPTOR: crate::BuiltinDescriptor = crate::BuiltinDescriptor {
    signatures: &signatures::BUBBLE_SIGNATURES,
    ..SCATTER_DESCRIPTOR
};
