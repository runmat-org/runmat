pub(super) type Broadcast3 = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<usize>);

// Shared constructor-domain kernel errors retain their canonical source identity.
pub(super) use runmat_builtins::{DATETIME_ERROR_INVALID_ARGUMENT, DATETIME_ERROR_INVALID_INPUT};
