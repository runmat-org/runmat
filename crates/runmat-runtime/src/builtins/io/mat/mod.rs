//! MATLAB MAT-file I/O builtins.

mod admission;
pub(crate) mod authority;
mod cooperation;
mod encoding;
pub(crate) mod function;
pub(crate) mod format;
pub(crate) mod strings;
pub mod load;
pub mod matfile;
pub(crate) mod records;
pub mod save;
pub mod stream;
#[cfg(test)]
pub(crate) mod tests;
