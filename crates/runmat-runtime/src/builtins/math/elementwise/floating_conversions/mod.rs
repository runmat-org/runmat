pub mod double;
pub mod single;

mod errors;
pub(crate) mod half;
pub(crate) mod cast;
pub(crate) mod fma;
pub(crate) mod stored_integer;
mod preparation;

#[cfg(test)]
mod test_support;
#[cfg(test)]
mod cast_owner_tests;
