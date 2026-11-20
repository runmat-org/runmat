//! Executor-neutral object, member, handle, and aggregate semantics.

pub mod cell;
pub mod dispatch;
pub(crate) mod handle_mutation;
pub mod indexing;
pub mod protocol;
pub mod resolve;
pub(crate) mod handle_validity;
