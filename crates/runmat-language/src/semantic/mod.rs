//! The general meaning layer every file type shares (decision 33): module and `.m` function
//! sources with their `FunctionFacts`, the module graph (imports, logical paths, cycles), symbol
//! binding and find-references, the operation catalog, the diagnostic type, and the workspace
//! paths the design file types name each other by.
//!
//! This came down from the `.fea` compiler unchanged in 0.7.4 step 0, so names still carry the
//! `Fea` prefix; [`workspace_path`] came down from `runmat-cad` and `runmat-circuit` in the same
//! step. Domain meaning (`.fea` studies, CAD features, circuits) stays in the domain
//! crates, which depend on this one.

pub mod binding;
pub mod diagnostic;
pub mod module_graph;
pub mod operations;
pub mod shown_paths;
pub mod source;
pub mod workspace_path;

pub use binding::*;
pub use diagnostic::*;
pub use module_graph::*;
pub use operations::*;
pub use source::*;
