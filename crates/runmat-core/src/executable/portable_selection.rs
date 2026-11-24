//! Publication role of the compiler's primary interactive source.
use super::ExecutableUnit;
use runmat_hir::{FunctionId, FunctionKind};
use runmat_types::{ClassIdentity, ClassMethodRole, ProgramSourceId};
use std::collections::{BTreeSet, HashSet};

pub(crate) enum SourceProductSelection {
    Script,
    Definitions,
    Constructor {
        class: ClassIdentity,
        source: ProgramSourceId,
    },
    Declaration {
        class: ClassIdentity,
        source: ProgramSourceId,
    },
}

impl SourceProductSelection {
    pub(crate) fn classify(
        unit: &ExecutableUnit,
        current: &HashSet<FunctionId>,
        primary: Option<ProgramSourceId>,
    ) -> Result<Self, String> {
        let source = primary.ok_or("interactive product has no primary source")?;
        if unit.primary_source_id()? != source {
            return Err("interactive product primary source differs from its source map".into());
        }
        // RegisterClass publication instructions do not constitute a script.
        // Inspect the typed entrypoint, including its kind, rather than the
        // nonempty bytecode or a source filename/display-name convention.
        if unit.mir().entrypoints.iter().any(|function| {
            unit.mir().functions.get(function).is_some_and(|metadata| {
                metadata.source == source && metadata.kind == FunctionKind::SyntheticEntrypoint
            })
        }) {
            return Ok(Self::Script);
        }
        if let Some(class) = unit.primary_declaration_only_class(source)? {
            return Ok(Self::Declaration { class, source });
        }
        let constructors = current
            .iter()
            .filter_map(|function| {
                let metadata = unit.mir().functions.get(function)?;
                let owner = metadata.class_method_owner.as_ref()?;
                (metadata.source == source
                    && !owner.is_static
                    && owner.role == ClassMethodRole::Constructor)
                    .then(|| owner.declaring_class.clone())
            })
            .collect::<BTreeSet<_>>();
        match constructors.len() {
            0 => Ok(Self::Definitions),
            1 => Ok(Self::Constructor {
                class: constructors.into_iter().next().unwrap(),
                source,
            }),
            _ => Err("primary source has ambiguous constructor classes".into()),
        }
    }

    pub(crate) fn declaration(&self) -> Option<&ClassIdentity> {
        match self {
            Self::Declaration { class, .. } => Some(class),
            _ => None,
        }
    }

    pub(crate) fn envelope(
        &self,
        unit: &ExecutableUnit,
        current: &HashSet<FunctionId>,
        primary: Option<ProgramSourceId>,
        interop: runmat_types::InteropManifest,
    ) -> Result<runmat_execution::ExecutableUnitEnvelope, String> {
        unit.portable_envelope_with_entrypoint(interop, Some(current), |unit| {
            self.portable_entrypoint(unit, current, primary)
        })
    }

    pub(super) fn portable_entrypoint(
        &self,
        unit: &ExecutableUnit,
        current: &HashSet<FunctionId>,
        primary: Option<ProgramSourceId>,
    ) -> Result<super::portable_entrypoint::PortableEntrypoint, String> {
        use super::portable_entrypoint;
        match self {
            Self::Script => {
                if current
                    .iter()
                    .any(|function| unit.functions().get_current(*function).is_none())
                {
                    return Err(
                        "selected script current definition is absent from its compiled unit"
                            .into(),
                    );
                }
                portable_entrypoint::script_entrypoint(unit)
            }
            Self::Constructor { class, source } => {
                portable_entrypoint::resolve_constructor_source(unit, class, *source)
            }
            Self::Declaration { class, source } => {
                portable_entrypoint::resolve_declaration_source(unit, class, *source)
            }
            Self::Definitions => portable_entrypoint::resolve_current_definition(
                unit,
                current,
                primary.ok_or("definition-only executable has no primary source")?,
            ),
        }
    }
}
