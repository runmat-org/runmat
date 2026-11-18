use runmat_types::{BuiltinId, ParallelRegionId, ProgramFunctionId};
use serde::{Deserialize, Serialize};

use crate::{ContractError, Digest};

/// Callable identity admitted by an isolated program worker.
///
/// Names are resolved against the frozen program/catalog before submission.
/// Captured values travel as ordinary task inputs, so workers never repeat
/// workspace or path resolution.
#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProgramCallable {
    Semantic {
        function: ProgramFunctionId,
        display_name: Option<String>,
    },
    Builtin {
        name: BuiltinId,
    },
    ParallelRegion {
        region: ParallelRegionId,
    },
    SpmdRegion {
        region: ParallelRegionId,
    },
    /// Opaque scheduler identity for an exact graph invocation root. Callable
    /// graphs retain their callable digest; a validated V15 Script root uses
    /// a role-separated primary-unit/artifact digest. The worker reconstructs
    /// and admits the target from its graph; this label never authorizes a
    /// semantic function or substitutes for the executable-unit entrypoint.
    GraphTarget {
        identity: Digest,
    },
}

impl ProgramCallable {
    pub fn semantic(function: ProgramFunctionId, display_name: Option<String>) -> Self {
        Self::Semantic {
            function,
            display_name,
        }
    }

    pub fn builtin(name: impl Into<String>) -> Result<Self, ContractError> {
        let callable = Self::Builtin {
            name: BuiltinId(name.into()),
        };
        callable.validate()?;
        Ok(callable)
    }

    pub fn parallel_region(region: ParallelRegionId) -> Self {
        Self::ParallelRegion { region }
    }

    pub fn spmd_region(region: ParallelRegionId) -> Self {
        Self::SpmdRegion { region }
    }

    pub fn graph_target(identity: Digest) -> Self {
        Self::GraphTarget { identity }
    }

    pub fn validate(&self) -> Result<(), ContractError> {
        match self {
            Self::Semantic { display_name, .. } => {
                if display_name
                    .as_deref()
                    .is_some_and(|name| name.trim().is_empty() || name.contains('\0'))
                {
                    return Err(ContractError::invalid(
                        "program callable",
                        "semantic display name is empty or contains NUL",
                    ));
                }
            }
            Self::Builtin { name } if name.0.trim().is_empty() || name.0.contains('\0') => {
                return Err(ContractError::invalid(
                    "program callable",
                    "builtin name is empty or contains NUL",
                ));
            }
            Self::Builtin { .. } => {}
            Self::ParallelRegion { .. } => {}
            Self::SpmdRegion { .. } => {}
            Self::GraphTarget { .. } => {}
        }
        Ok(())
    }

    pub fn semantic_function(&self) -> Option<ProgramFunctionId> {
        match self {
            Self::Semantic { function, .. } => Some(*function),
            Self::ParallelRegion { region } => Some(region.0.function),
            Self::SpmdRegion { region } => Some(region.0.function),
            Self::Builtin { .. } | Self::GraphTarget { .. } => None,
        }
    }

    pub fn recipe_entrypoint(&self) -> String {
        match self {
            Self::Semantic { function, .. } => function.0.to_string(),
            Self::Builtin { name } => format!("builtin:{}", name.0),
            Self::ParallelRegion { region } => format!(
                "parallel-region:{}:{}",
                region.0.function.0, region.0.ordinal
            ),
            Self::SpmdRegion { region } => {
                format!("spmd-region:{}:{}", region.0.function.0, region.0.ordinal)
            }
            Self::GraphTarget { identity } => format!("graph-target:{identity}"),
        }
    }

    pub fn display_name(&self) -> String {
        match self {
            Self::Semantic {
                function,
                display_name,
            } => display_name
                .clone()
                .unwrap_or_else(|| format!("function#{}", function.0)),
            Self::Builtin { name } => name.0.clone(),
            Self::ParallelRegion { region } => {
                format!("parfor region {}:{}", region.0.function.0, region.0.ordinal)
            }
            Self::SpmdRegion { region } => {
                format!("spmd region {}:{}", region.0.function.0, region.0.ordinal)
            }
            Self::GraphTarget { identity } => format!("graph target {identity}"),
        }
    }

    pub fn identity_digest(&self) -> Digest {
        Digest::sha256(format!(
            "runmat-program-callable-v1\0{}",
            self.recipe_entrypoint()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::ProgramCallable;
    use runmat_types::BuiltinId;

    #[test]
    fn builtin_constructor_resolves_to_the_shared_identity_type() {
        let callable = ProgramCallable::builtin("mean").expect("valid builtin identity");
        assert_eq!(
            callable,
            ProgramCallable::Builtin {
                name: BuiltinId("mean".into())
            }
        );
    }

    #[test]
    fn builtin_wire_shape_remains_a_plain_name() {
        let callable = ProgramCallable::builtin("mean").expect("valid builtin identity");
        assert_eq!(
            serde_json::to_value(callable).expect("serialize callable"),
            serde_json::json!({ "kind": "builtin", "name": "mean" })
        );
    }

    #[test]
    fn opaque_graph_target_retains_existing_wire_and_identity_domain() {
        let digest = crate::Digest::sha256(b"existing-graph-target");
        let target = ProgramCallable::graph_target(digest);
        assert_eq!(
            serde_json::to_value(&target).unwrap(),
            serde_json::json!({ "kind": "graph_target", "identity": digest })
        );
        assert_eq!(target.recipe_entrypoint(), format!("graph-target:{digest}"));
        assert_eq!(
            target.identity_digest(),
            crate::Digest::sha256(
                format!("runmat-program-callable-v1\0graph-target:{digest}").as_bytes()
            )
        );
        assert_eq!(target.semantic_function(), None);
    }

    #[test]
    fn builtin_constructor_rejects_unresolved_names() {
        assert!(ProgramCallable::builtin("  ").is_err());
        assert!(ProgramCallable::builtin("bad\0name").is_err());
    }
}
