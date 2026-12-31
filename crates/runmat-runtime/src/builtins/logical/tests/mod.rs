//! Logical test predicates (`isnan`, `isfinite`, `isinf`, etc.).

pub mod allfinite;
mod classification;
pub mod iscell;
pub mod iscellstr;
pub mod isfinite;
pub mod isgpuarray;
pub mod isinf;
pub mod islogical;
pub mod isnan;
pub mod isnumeric;
pub mod isreal;
pub mod issparse;
pub mod isstruct;
pub(in crate::builtins) mod metadata;
