//! Zero-input constructor projection for one frozen TestCase activation.

use runmat_parser::Stmt;
use runmat_types::{ClassIdentity, ClassMethodRole, ProgramSourceId, Span};

use super::super::super::dynamic::{
    class_constructor_declaration, lower_default_constructor, selected_frozen_test_declaration,
    ClassConstructorDeclaration,
};
use std::path::Path;

use super::{CapturedTestSourceAuthority, CompanionSourceDiscovery, HashSet};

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
        let framework = runmat_types::standard::UNIT_TEST_CASE;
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
        if declarations.contains_key(framework.display_name())
            || declarations.contains_key(class.display_name())
        {
            return Err("a frozen TestCase class has competing source declarations".into());
        }

        let mut classes = vec![root];
        let mut seen = HashSet::from([class.clone()]);
        let mut authored_index = None;
        loop {
            let parent = classes.last().expect("selected class").parent.clone();
            if parent.is(framework) {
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
                    if authored_index.replace(classes.len()).is_some() {
                        // The ordinary authored parent needs an implicit
                        // constructor site of its own if it does not already
                        // dispatch to the rest of this ancestry. Do not edit
                        // its pre-initialization or jump over another body.
                        return Err("frozen TestCase default construction requires an additional authored superclass initialization".into());
                    }
                }
            }
            classes.push(parent);
        }
        let last_constructor = authored_index.unwrap_or(0);
        for (ordinal, stage) in classes.iter().enumerate().take(last_constructor + 1) {
            if stage.authored != ClassConstructorDeclaration::Absent {
                continue;
            }
            let statement = match stage.location {
                Location::Primary(index) => &mut primary[index],
                Location::Companion(index) => &mut companions.statements[index].statement,
            };
            // A default forwards the actual supplied inputs to its first
            // declared parent. The test scheduler supplied none. If no
            // authored initializer exists, the normal object owner already
            // initialized all inherited property defaults in this receiver.
            let invoke_parent = (ordinal < last_constructor).then_some(&stage.parent);
            if !lower_default_constructor(&stage.class, statement, invoke_parent) {
                return Err("frozen TestCase default constructor changed its declaration".into());
            }
        }
        Ok(Some(Self {
            classes,
            last_constructor,
        }))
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
    })
}
