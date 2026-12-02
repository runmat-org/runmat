//! Source-facing FEA compiler boundaries.
//!
//! This crate owns the `.fea` domain: semantic compilation into canonical analysis contracts, and
//! the host requests only `.fea` makes (geometry inspection, execution profiles). The general
//! machinery it builds on (module and function sources, the module graph, binding, the operation
//! catalog and diagnostics) lives in `runmat-language` and is re-exported here. It never owns
//! numerical execution, runtime values, filesystem implementations, or scheduler policy.

pub mod authoring;
pub mod compiler;
pub mod operations;
pub mod reference;
pub mod semantic;
pub mod source;

pub use authoring::{FeaAuthoringWordRole, FeaContextualWord};
pub use compiler::*;
pub use operations::*;
pub use runmat_language::semantic::*;
pub use runmat_language::FeaModelDefinitionKind;
pub use semantic::*;
pub use source::*;
