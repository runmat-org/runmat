use super::*;

#[path = "selected_class/product.rs"]
mod product;
pub use product::{SelectedClassProduct, SelectedDeclarationProduct};

fn selected_declarations<'a>(
    units: &[&'a crate::AdmittedExecutableUnit],
    selected_class: &runmat_types::ClassIdentity,
) -> VmResult<(Vec<&'a Instr>, HashMap<runmat_types::ClassIdentity, usize>)> {
    let instructions = units.iter().flat_map(|unit| {
        unit.bytecode().instructions.iter().chain(
            unit.registry()
                .functions
                .values()
                .flat_map(|body| body.instructions.iter()),
        )
    });
    selected_declarations_from(instructions, selected_class)
}

fn selected_declarations_from<'a>(
    instructions: impl IntoIterator<Item = &'a Instr>,
    selected_class: &runmat_types::ClassIdentity,
) -> VmResult<(Vec<&'a Instr>, HashMap<runmat_types::ClassIdentity, usize>)> {
    let mut by_class: HashMap<runmat_types::ClassIdentity, Vec<&Instr>> = HashMap::new();
    for instruction in instructions {
        if let Instr::RegisterClass { name, .. } = instruction {
            by_class.entry(name.clone()).or_default().push(instruction);
        }
    }
    let mut selected = Vec::new();
    let mut indices = HashMap::new();
    let mut complete = std::collections::HashSet::new();
    let mut active = std::collections::HashSet::new();
    let mut pending = vec![(selected_class, false)];
    while let Some((class, returning)) = pending.pop() {
        if returning {
            active.remove(class);
            complete.insert(class);
            continue;
        }
        if complete.contains(class) {
            continue;
        }
        if !active.insert(class) {
            return Err(mex(
                "ClassInheritanceCycle",
                "selected class declarations contain an inheritance cycle",
            ));
        }
        let Some(candidates) = by_class.get(class) else {
            active.remove(class);
            complete.insert(class);
            continue;
        };
        let declaration = candidates[0];
        if candidates
            .iter()
            .skip(1)
            .any(|candidate| !same_class_registration(declaration, candidate))
        {
            return Err(mex(
                "ClassMetadataConflict",
                "selected class has conflicting declarations",
            ));
        }
        indices.insert(class.clone(), selected.len());
        let (parents, _) = declaration
            .class_parents()
            .map_err(|error| mex("ClassProductInvalid", error))?;
        pending.push((class, true));
        pending.extend(parents.iter().rev().map(|parent| (parent, false)));
        selected.push(declaration);
    }
    Ok((selected, indices))
}

/// Publish only the exact selected constructor's class ancestry. Companion
/// declarations in the same compiled source are not dependencies of this call.
pub fn prepare_admitted_execution_metadata_for_class_batch(
    units: &[&crate::AdmittedExecutableUnit],
    selected_class: &runmat_types::ClassIdentity,
) -> VmResult<()> {
    let (declarations, indices) = selected_declarations(units, selected_class)?;
    if declarations.is_empty() {
        return Err(mex(
            "ClassMetadataMissing",
            "selected constructor lacks its class declaration",
        ));
    }
    register_native_class_metadata(declarations, &indices, true, None)
}

impl SelectedClassProduct {
    pub fn register_admitted_ancestry(
        &self,
        units: &[&crate::AdmittedExecutableUnit],
    ) -> VmResult<()> {
        let (declarations, indices) = selected_declarations(units, self.class())?;
        if declarations.is_empty() {
            return Err(mex(
                "ClassMetadataMissing",
                "selected constructor lacks its class declaration",
            ));
        }
        register_native_class_metadata(declarations, &indices, true, Some(self))
    }
}

/// External parents at the edges of the selected local ancestry, in declared
/// graph order. Unrelated classes are never selected by this search.
pub fn unresolved_admitted_class_parents_for(
    unit: &crate::AdmittedExecutableUnit,
    selected_class: &runmat_types::ClassIdentity,
) -> VmResult<Vec<runmat_types::ClassIdentity>> {
    let (declarations, indices) = selected_declarations(&[unit], selected_class)?;
    if declarations.is_empty() {
        return Err(mex(
            "ClassMetadataMissing",
            "selected constructor lacks its class declaration",
        ));
    }
    let mut unresolved = Vec::new();
    for declaration in declarations {
        let (parents, _) = declaration
            .class_parents()
            .map_err(|error| mex("ClassProductInvalid", error))?;
        for parent in parents {
            if !indices.contains_key(parent)
                && !runmat_runtime::class_registry::has_intrinsic_implicit_constructor(parent)
                && !unresolved.contains(parent)
            {
                unresolved.push(parent.clone());
            }
        }
    }
    Ok(unresolved)
}
