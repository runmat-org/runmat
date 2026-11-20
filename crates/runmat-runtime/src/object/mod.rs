//! Executor-neutral object, member, handle, and aggregate semantics.

pub mod cell;
pub mod dispatch;
pub(crate) mod handle_mutation;
pub mod indexing;
pub mod protocol;
pub mod resolve;
mod stored_property_wait;
pub(crate) mod handle_validity;
