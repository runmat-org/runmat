//! Zero-input constructor projection for one frozen TestCase activation.

use runmat_parser::Stmt;
use runmat_types::{ClassIdentity, ClassMethodRole, ProgramSourceId, Span};

use super::super::super::dynamic::{
    class_constructor_declaration, lower_default_constructor, selected_frozen_test_declaration,
    ClassConstructorDeclaration,
};
use std::path::Path;

use super::{authored_constructor, CapturedTestSourceAuthority, CompanionSourceDiscovery, HashSet};

#[derive(Clone, Copy)]
enum Location {
    Primary(usize),
    Companion(usize),
}

struct ClassStage {
    class: ClassIdentity,
    parent: ClassIdentity,
    location: Location,
    authored: ClassConstructorDeclaration,
    implicit_guard: bool,
}

pub(super) struct Plan {
    classes: Vec<ClassStage>,
    last_constructor: usize,
}

impl Plan {
    pub(super) fn lower(
        authority: &CapturedTestSourceAuthority<'_>,
        class: &ClassIdentity,
        span: Span,
        primary: &mut [Stmt],
        companions: &mut CompanionSourceDiscovery,
    ) -> Result<Option<Self>, String> {
        let index = selected_frozen_test_declaration(class, span, primary)
            .map_err(|error| error.to_string())?;
        let Stmt::ClassDef { members, .. } = &primary[index] else {
            unreachable!("selected primary class declaration")
        };
        if class_constructor_declaration(class, members) != ClassConstructorDeclaration::Absent {
            // Keep an authored root constructor on its ordinary path.
            return Ok(None);
        }
        let root = stage(class.clone(), Location::Primary(index), &primary[index])?;
        use runmat_types::standard::{is_test_case_base, TEST_CASE_BASES};
        let declarations: std::collections::HashMap<_, Vec<_>> = {
            let mut index = std::collections::HashMap::new();
            for (ordinal, discovered) in companions.statements.iter().enumerate() {
                if let Stmt::ClassDef { name, .. } = &discovered.statement {
                    index
                        .entry(name.as_str())
                        .or_insert_with(Vec::new)
                        .push(ordinal);
                }
            }
            index
        };
        if TEST_CASE_BASES
            .iter()
            .any(|base| declarations.contains_key(base.display_name()))
            || declarations.contains_key(class.display_name())
        {
            return Err("a frozen TestCase class has competing source declarations".into());
        }

        let mut classes = vec![root];
        let mut seen = HashSet::from([class.clone()]);
        let mut authored_index = None;
        loop {
            let parent = classes.last().expect("selected class").parent.clone();
            if is_test_case_base(parent.display_name()) {
                break;
            }
            if !seen.insert(parent.clone()) {
                return Err("frozen TestCase default construction has cyclic ancestry".into());
            }
            let Some([ordinal]) = declarations.get(parent.display_name()).map(Vec::as_slice) else {
                return Err("frozen TestCase superclass does not have one selected source".into());
            };
            let discovered = &companions.statements[*ordinal];
            let source = discovered
                .source
                .as_ref()
                .and_then(|source| Some((source.fullpath_name.as_ref()?, source.text.as_str())));
            if source.is_none_or(|(path, text)| {
                authority.captured_text_for(Path::new(path)) != Some(text)
            }) {
                return Err("frozen TestCase superclass is outside its captured source".into());
            }
            let parent = stage(parent, Location::Companion(*ordinal), &discovered.statement)?;
            match parent.authored {
                ClassConstructorDeclaration::Absent => {}
                ClassConstructorDeclaration::Unresolved => {
                    return Err(
                        "frozen TestCase superclass constructor has no selected body".into(),
                    )
                }
                ClassConstructorDeclaration::Body => {
                    authored_index = Some(classes.len());
                }
            }
            classes.push(parent);
        }
        let last_constructor = authored_index.unwrap_or(0);
        for (ordinal, stage) in classes.iter_mut().enumerate().take(last_constructor + 1) {
            let invokes_parent = ordinal < last_constructor;
            if stage.authored == ClassConstructorDeclaration::Body {
                let Location::Companion(index) = stage.location else {
                    unreachable!("the selected root is a generated default")
                };
                let discovered = &mut companions.statements[index];
                let source = discovered
                    .source
                    .as_ref()
                    .expect("checked frozen companion");
                stage.implicit_guard = authored_constructor::prepare(
                    &stage.class,
                    &stage.parent,
                    &mut discovered.statement,
                    &source.text,
                    invokes_parent,
                )?;
                continue;
            }
            let statement = match stage.location {
                Location::Primary(index) => &mut primary[index],
                Location::Companion(index) => &mut companions.statements[index].statement,
            };
            // Only the scheduler root has a fixed zero-input contract.
            // An intermediate default forwards explicit child arguments.
            let invoke_parent = invokes_parent.then_some(&stage.parent);
            if !lower_default_constructor(&stage.class, statement, invoke_parent, ordinal != 0) {
                return Err("frozen TestCase default constructor changed its declaration".into());
            }
        }
        Ok(Some(Self {
            classes,
            last_constructor,
        }))
    }

    pub(super) fn compiler_initializers(
        &self,
        primary_statements: usize,
        statement_sources: &[ProgramSourceId],
    ) -> Result<Vec<runmat_vm::FrozenTestSuperclassInitialization>, String> {
        self.classes
            .iter()
            .filter(|stage| stage.implicit_guard)
            .map(|stage| {
                let statement = match stage.location {
                    Location::Primary(index) => Some(index),
                    Location::Companion(index) => primary_statements.checked_add(index),
                };
                let source = statement
                    .and_then(|index| statement_sources.get(index))
                    .copied()
                    .ok_or("frozen superclass initializer lost its compiler source ordinal")?;
                Ok(runmat_vm::FrozenTestSuperclassInitialization {
                    source,
                    class: stage.class.clone(),
                    parent: stage.parent.clone(),
                })
            })
            .collect()
    }

    /// Cross-check compiler ownership after the AST projection. In particular
    /// a declared but unbound or static parent may not become a no-op call.
    pub(super) fn verify(
        &self,
        mir: &runmat_mir::MirAssembly,
        primary_source: Option<ProgramSourceId>,
    ) -> Result<(), String> {
        for (ordinal, stage) in self.classes.iter().enumerate() {
            let mut matching = mir
                .classes
                .iter()
                .filter(|declaration| stage.class.matches_qualified_name(&declaration.name));
            let selected = matching
                .next()
                .ok_or("generated TestCase lacks its lowered class declaration")?;
            if matching.next().is_some()
                || (ordinal == 0 && Some(selected.source) != primary_source)
            {
                return Err("generated TestCase differs from its frozen source authority".into());
            }
            let mut constructors = selected
                .methods
                .iter()
                .filter(|method| !method.is_static && method.role == ClassMethodRole::Constructor);
            if ordinal > self.last_constructor {
                if constructors.next().is_some() {
                    return Err("generated TestCase would omit a superclass initializer".into());
                }
                continue;
            }
            let constructor = constructors
                .next()
                .ok_or("generated TestCase lacks a selected constructor")?;
            if constructors.next().is_some()
                || mir.functions.get(&constructor.function).is_none_or(|body| {
                    body.source != selected.source
                        || body.class_method_owner.as_ref().is_none_or(|owner| {
                            owner.is_static
                                || owner.role != ClassMethodRole::Constructor
                                || owner.declaring_class != stage.class
                        })
                })
                || !mir.bodies.contains_key(&constructor.function)
            {
                return Err(
                    "generated TestCase constructor lacks its exact executable body".into(),
                );
            }
        }
        Ok(())
    }
}

fn stage(class: ClassIdentity, location: Location, statement: &Stmt) -> Result<ClassStage, String> {
    let Stmt::ClassDef {
        super_class,
        direct_superclasses,
        members,
        ..
    } = statement
    else {
        return Err("frozen TestCase class declaration is absent".into());
    };
    let parent = match direct_superclasses {
        Some(parents) => match parents.names.as_slice() {
            [parent] => Some(parent),
            _ => None,
        },
        None => super_class.as_ref(),
    }
    .ok_or("frozen TestCase default construction requires one selected superclass")?;
    let parent = ClassIdentity::new(parent).map_err(|error| error.to_string())?;
    Ok(ClassStage {
        authored: class_constructor_declaration(&class, members),
        class,
        parent,
        location,
        implicit_guard: false,
    })
}
