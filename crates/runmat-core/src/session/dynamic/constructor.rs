use runmat_runtime::{build_runtime_error, RuntimeError};

/// Package class files spell their classdef locally (`Class`) while the
/// selected source identity is qualified (`pkg.Class`). Validate that lexical
/// declaration before giving the primary AST its typed selected identity.
/// This is source admission, not a runtime name fallback.
pub(super) fn qualify_requested_source_classdef(
    phase: &runmat_runtime::user_functions::DynamicFunctionLoadPhase,
    body: &mut [runmat_parser::Stmt],
) -> Result<(), RuntimeError> {
    let requested = match phase {
        runmat_runtime::user_functions::DynamicFunctionLoadPhase::RegisteredConstructorSource(
            requested,
        )
        | runmat_runtime::user_functions::DynamicFunctionLoadPhase::Handle {
            class: Some(requested),
            ..
        } => requested,
        _ => return Ok(()),
    };
    let mut declarations = body.iter().filter_map(|stmt| {
        if let runmat_parser::Stmt::ClassDef { name, .. } = stmt {
            Some(name)
        } else {
            None
        }
    });
    let Some(declared) = declarations.next() else {
        return Err(source_mismatch());
    };
    if declarations.next().is_some() {
        return Err(source_mismatch());
    }
    let declared_identity =
        runmat_types::ClassIdentity::new(declared.as_str()).map_err(|_| source_mismatch())?;
    let source_local_class = declared_identity.qualified_name().0.len() == 1
        && declared_identity.qualified_name().0.last() == requested.qualified_name().0.last();
    if declared_identity != *requested && !source_local_class {
        return Err(source_mismatch());
    }
    super::super::compile::qualify_companion_classdefs(body, requested.display_name());
    Ok(())
}

/// A class file in a package folder (`+pkg/Class.m`) spells its classdef
/// locally. A call by name (`feval('pkg.Class')`) selects the file through the
/// qualified name, so the declaration takes that package identity here. The
/// name used to find the source and the constructor is unchanged.
pub(super) fn qualify_package_class_source(
    name: &str,
    phase: &runmat_runtime::user_functions::DynamicFunctionLoadPhase,
    body: &mut [runmat_parser::Stmt],
) {
    if !matches!(
        phase,
        runmat_runtime::user_functions::DynamicFunctionLoadPhase::AfterSemantic
    ) || !name.contains('.')
    {
        return;
    }
    let mut declarations = body.iter().filter_map(|stmt| match stmt {
        runmat_parser::Stmt::ClassDef { name, .. } => Some(name),
        _ => None,
    });
    let leaf = name.rsplit('.').next().unwrap_or(name);
    match (declarations.next(), declarations.next()) {
        (Some(declared), None) if declared == leaf => {
            super::super::compile::qualify_companion_classdefs(body, name);
        }
        _ => {}
    }
}

/// A cold `@name` may select a class file before that class is registered.
/// Its source declaration must still match the selected typed path identity
/// before we issue a constructor handle from the compiled body.
pub(super) fn qualify_handle_source_classdef(
    name: &str,
    body: &mut [runmat_parser::Stmt],
) -> Result<(), RuntimeError> {
    if !body
        .iter()
        .any(|stmt| matches!(stmt, runmat_parser::Stmt::ClassDef { .. }))
    {
        return Ok(());
    }
    let class = runmat_types::ClassIdentity::new(name).map_err(|_| source_mismatch())?;
    qualify_requested_source_classdef(
        &runmat_runtime::user_functions::DynamicFunctionLoadPhase::Handle {
            class: Some(class),
            selected_source: None,
        },
        body,
    )
}

fn source_mismatch() -> RuntimeError {
    build_runtime_error("selected source does not define the registered class constructor")
        .with_identifier("RunMat:ConstructorSourceMismatch")
        .build()
}

/// Materialize the language's zero-input default constructor for a directly
/// selected root class file. The retained body is owned by the original class
/// declaration, and the VM initializes its output using the normal selected
/// constructor receiver. A class-only dependency never needs this body.
pub(super) fn lower_selected_root_default_constructor(
    name: &str,
    body: &mut [runmat_parser::Stmt],
) -> Result<Option<runmat_types::ClassIdentity>, RuntimeError> {
    let Some(index) = primary_class_declaration(body) else {
        return Ok(None);
    };
    let declaration = &mut body[index];
    let requested = runmat_types::ClassIdentity::new(name).map_err(|_| source_mismatch())?;
    // A root class, or one whose only superclass is intrinsic `handle` or
    // `matlab.*` (other than TestCase), has no authored parent body to call.
    let runmat_parser::Stmt::ClassDef {
        super_class,
        direct_superclasses,
        ..
    } = &*declaration
    else {
        return Ok(None);
    };
    let parents: Vec<&str> = match direct_superclasses {
        Some(parents) => parents.names.iter().map(String::as_str).collect(),
        None => super_class.as_deref().into_iter().collect(),
    };
    let intrinsic_parent = |parent: &str| {
        parent != runmat_types::standard::UNIT_TEST_CASE.display_name()
            && (parent == "handle" || parent.starts_with("matlab."))
    };
    if !matches!(parents.as_slice(), [] | [_])
        || parents.iter().any(|parent| !intrinsic_parent(parent))
    {
        return Ok(None);
    }
    Ok(lower_default_constructor(&requested, declaration, None, false).then_some(requested))
}

/// Give an authored class that declares no constructor the language's
/// default constructor: a zero-input body whose output is the selected
/// receiver, so its instances carry their issuing declaration receipt the
/// same as instances of a class with an authored constructor. An authored
/// superclass (one of `authored`) is initialized by calling its constructor
/// with no inputs. An intrinsic `handle` or `matlab.*` superclass has no
/// authored body to call; the selected projection initializes the receiver.
/// TestCase classes are left to the test source authority, and a class whose
/// superclass is neither authored here nor intrinsic, or that has several
/// superclasses, is left unchanged.
pub(in crate::session) fn lower_authored_default_constructor(
    declaration: &mut runmat_parser::Stmt,
    authored: &std::collections::HashSet<String>,
) -> bool {
    let runmat_parser::Stmt::ClassDef {
        name,
        super_class,
        direct_superclasses,
        ..
    } = &*declaration
    else {
        return false;
    };
    let Ok(class) = runmat_types::ClassIdentity::new(name.as_str()) else {
        return false;
    };
    let parents: Vec<&str> = match direct_superclasses {
        Some(parents) => parents.names.iter().map(String::as_str).collect(),
        None => super_class.as_deref().into_iter().collect(),
    };
    let framework = runmat_types::standard::UNIT_TEST_CASE.display_name();
    // Numeric enumeration classes have no authored body for their
    // intrinsic parent. Emit the same constructor used by named members so
    // a conversion reaches the admitted enumeration table.
    let numeric_enum = matches!(&*declaration, runmat_parser::Stmt::ClassDef { members,.. } if members.iter().any(|m|matches!(m,runmat_parser::ClassMember::Enumeration {..})));
    let parent = match parents.as_slice() {
        [] => None,
        [parent] if *parent == framework => return false,
        [parent] if authored.contains(*parent) => match runmat_types::ClassIdentity::new(*parent) {
            Ok(parent) => Some(parent),
            Err(_) => return false,
        },
        [parent]
            if numeric_enum
                && runmat_types::ClassIdentity::new(*parent).is_ok_and(|id| {
                    runmat_runtime::class_registry::has_intrinsic_implicit_constructor(&id)
                }) =>
        {
            None
        }
        [parent] if *parent == "handle" || parent.starts_with("matlab.") => None,
        _ => return false,
    };
    lower_default_constructor(&class, declaration, parent.as_ref(), false)
}

/// Retain the implicit constructor of an interactive class that directly
/// inherits the intrinsic TestCase. The normal constructor product owns the
/// generated body and handle defaults; no mutable class registry establishes
/// the framework ancestry or supplies the constructor after publication.
pub(in crate::session) fn lower_interactive_test_case_default_constructor(
    body: &mut [runmat_parser::Stmt],
) -> Result<(), RuntimeError> {
    let Some(index) = primary_class_declaration(body) else {
        return Ok(());
    };
    let declaration = &mut body[index];
    let runmat_parser::Stmt::ClassDef {
        name,
        super_class,
        direct_superclasses,
        ..
    } = declaration
    else {
        unreachable!("selected primary class declaration");
    };
    let parent = match direct_superclasses {
        Some(parents) => match parents.names.as_slice() {
            [parent] => Some(parent.as_str()),
            _ => None,
        },
        None => super_class.as_deref(),
    };
    let framework = runmat_types::standard::UNIT_TEST_CASE;
    if parent == Some(framework.display_name()) {
        let class =
            runmat_types::ClassIdentity::new(name.as_str()).map_err(|_| source_mismatch())?;
        if !class.is(framework) {
            // The intrinsic parent has no authored body to call. As for a
            // frozen TestCase default, the selected projection initializes
            // its output before this empty zero-input body executes.
            lower_default_constructor(&class, declaration, None, false);
        }
    }
    Ok(())
}

/// Resolve the root from the exact test discovery coordinate before
/// either an authored or generated constructor can be selected.
pub(in crate::session) fn selected_frozen_test_declaration(
    requested: &runmat_types::ClassIdentity,
    expected_span: runmat_types::Span,
    body: &[runmat_parser::Stmt],
) -> Result<usize, RuntimeError> {
    let index = primary_class_declaration(body).ok_or_else(source_mismatch)?;
    if !matches!(
        &body[index],
        runmat_parser::Stmt::ClassDef { name, span, .. }
            if *span == expected_span && name.as_str() == requested.display_name()
    ) {
        return Err(source_mismatch());
    }
    Ok(index)
}

fn primary_class_declaration(body: &[runmat_parser::Stmt]) -> Option<usize> {
    use runmat_parser::Stmt;
    // Mixed script/class source cannot select a callable class from an
    // incidental declaration. Nor may one class pick a sibling declaration.
    if !runmat_static_analysis::project::composition::is_class_source_body(body) {
        return None;
    }
    let mut classes = body
        .iter()
        .enumerate()
        .filter_map(|(index, stmt)| matches!(stmt, Stmt::ClassDef { .. }).then_some(index));
    let declaration = classes.next()?;
    classes.next().is_none().then_some(declaration)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::session) enum ClassConstructorDeclaration {
    Absent,
    Body,
    Unresolved,
}

pub(in crate::session) fn class_constructor_declaration(
    class: &runmat_types::ClassIdentity,
    members: &[runmat_parser::ClassMember],
) -> ClassConstructorDeclaration {
    use runmat_parser::{ClassMember, Expr, Stmt};
    let leaf = class.display_name().rsplit('.').next().expect("class leaf");
    let mut result = ClassConstructorDeclaration::Absent;
    for stmt in members.iter().flat_map(|member| match member {
        ClassMember::Methods { body, .. } => body.as_slice(),
        _ => &[],
    }) {
        let candidate = match stmt {
            Stmt::Function { name, .. } if name == leaf => ClassConstructorDeclaration::Body,
            // Unresolved or external declarations also prevent synthesis.
            Stmt::Assign(_, Expr::FuncCall(name, ..), ..)
            | Stmt::ExprStmt(Expr::FuncCall(name, ..), ..)
                if name == leaf =>
            {
                ClassConstructorDeclaration::Unresolved
            }
            _ => continue,
        };
        if result != ClassConstructorDeclaration::Absent {
            return ClassConstructorDeclaration::Unresolved;
        }
        result = candidate;
    }
    result
}

pub(in crate::session) fn lower_default_constructor(
    requested: &runmat_types::ClassIdentity,
    declaration: &mut runmat_parser::Stmt,
    parent: Option<&runmat_types::ClassIdentity>,
    forwards_inputs: bool,
) -> bool {
    use runmat_parser::{ClassMember, Expr, Stmt};
    let Stmt::ClassDef {
        name: declared,
        members,
        span,
        ..
    } = declaration
    else {
        return false;
    };
    let leaf = requested
        .display_name()
        .rsplit('.')
        .next()
        .expect("validated class identity has a leaf");
    if declared.as_str() != requested.display_name() && declared.as_str() != leaf {
        return false;
    }
    if class_constructor_declaration(requested, members) != ClassConstructorDeclaration::Absent {
        return false;
    }
    // The root scheduler supplies zero inputs. A generated default entered
    // by an authored child forwards its actual input sequence unchanged.
    let body = parent.map_or_else(Vec::new, |parent| {
        let args = if forwards_inputs {
            vec![Expr::IndexCell(
                Box::new(Expr::Ident("varargin".to_owned(), *span)),
                vec![Expr::Colon(*span)],
                *span,
            )]
        } else {
            Vec::new()
        };
        vec![superclass_initialization(
            requested, parent, "obj", args, *span,
        )]
    });
    *declared = requested.display_name().to_owned();
    members.push(ClassMember::Methods {
        attributes: Vec::new(),
        body: vec![Stmt::Function {
            name: leaf.to_owned(),
            inputs: runmat_parser::FunctionInputDeclarations {
                signature: if forwards_inputs {
                    vec![runmat_parser::FunctionInputDeclaration::Named {
                        name: "varargin".to_owned(),
                        span: *span,
                    }]
                } else {
                    Vec::new()
                },
                argument_blocks: Vec::new(),
            },
            outputs: vec!["obj".to_owned()],
            body,
            isolated: false,
            is_async: false,
            span: *span,
        }],
        span: *span,
    });
    true
}

fn superclass_initialization(
    class: &runmat_types::ClassIdentity,
    parent: &runmat_types::ClassIdentity,
    output: &str,
    args: Vec<runmat_parser::Expr>,
    span: runmat_types::Span,
) -> runmat_parser::Stmt {
    runmat_parser::Stmt::Assign(
        output.to_owned(),
        superclass_call(class, parent, args, span),
        true,
        span,
    )
}

pub(in crate::session) fn superclass_call(
    class: &runmat_types::ClassIdentity,
    parent: &runmat_types::ClassIdentity,
    args: Vec<runmat_parser::Expr>,
    span: runmat_types::Span,
) -> runmat_parser::Expr {
    runmat_parser::Expr::SuperConstructorCall {
        current_class: class.display_name().to_owned(),
        super_class: parent.display_name().to_owned(),
        args,
        span,
    }
}

/// A registered class may ask the source loader for its unresolved constructor,
/// but a same-named ordinary function (or another class's method) cannot
/// replace the class construction path. Check before publication or invocation.
pub(super) fn require_requested_source_constructor(
    phase: &runmat_runtime::user_functions::DynamicFunctionLoadPhase,
    owner: Option<&runmat_types::ClassMethodOwner>,
) -> Result<(), RuntimeError> {
    let requested = match phase {
        runmat_runtime::user_functions::DynamicFunctionLoadPhase::RegisteredConstructorSource(
            requested,
        )
        | runmat_runtime::user_functions::DynamicFunctionLoadPhase::Handle {
            class: Some(requested),
            ..
        } => requested,
        _ => return Ok(()),
    };
    if owner.is_some_and(|owner| {
        owner.role == runmat_types::ClassMethodRole::Constructor
            && !owner.is_static
            && &owner.declaring_class == requested
    }) {
        return Ok(());
    }
    Err(source_mismatch())
}

/// The constructor branch is selected only from the exact admitted function,
/// never from the requested source spelling or a method-name heuristic.
pub(super) fn admitted_constructor_owner(
    unit: &crate::ExecutableUnit,
    bound: &runmat_vm::RuntimeBoundExecutableUnit,
    origin: runmat_execution::FunctionBindingOrigin,
) -> Result<Option<runmat_types::ClassMethodOwner>, RuntimeError> {
    let Some(function) = bound.entrypoint_function() else {
        return Ok(None);
    };
    let owner = registered_constructor_owner(bound.registry(), function, origin)?;
    let metadata = unit.mir().functions.get(&function).ok_or_else(|| {
        build_runtime_error("admitted constructor lacks its MIR declaration")
            .with_identifier("RunMat:ConstructorOwnerInvalid")
            .build()
    })?;
    let body = bound.registry().get(function).ok_or_else(|| {
        build_runtime_error("admitted constructor lacks its compiled body")
            .with_identifier("RunMat:ConstructorOwnerInvalid")
            .build()
    })?;
    if metadata.class_method_owner != body.class_method_owner {
        return Err(
            build_runtime_error("admitted method owner disagrees with its compiled body")
                .with_identifier("RunMat:ConstructorOwnerInvalid")
                .build(),
        );
    }
    let Some(owner) = owner else {
        return Ok(None);
    };
    if !matches!(
        metadata.kind,
        runmat_hir::FunctionKind::ClassMethod {
            is_static: false,
            role: runmat_types::ClassMethodRole::Constructor,
        }
    ) || metadata.class_method_owner.as_ref() != Some(&owner)
    {
        return Err(
            build_runtime_error("admitted constructor owner disagrees with its binding")
                .with_identifier("RunMat:ConstructorOwnerInvalid")
                .build(),
        );
    }
    Ok(Some(owner))
}

/// Cached products retain the same admitted function registry and immutable
/// origin checked on the cold path. Rebinding changes only runtime-local
/// source leases, not this typed method declaration.
pub(super) fn retained_constructor_owner(
    admitted: &runmat_vm::AdmittedExecutableUnit,
    origin: runmat_execution::FunctionBindingOrigin,
) -> Result<Option<runmat_types::ClassMethodOwner>, RuntimeError> {
    let Some(function) = admitted.entrypoint_function() else {
        return Ok(None);
    };
    registered_constructor_owner(admitted.registry(), function, origin)
}

fn registered_constructor_owner(
    registry: &runmat_vm::FunctionRegistry,
    function: runmat_hir::FunctionId,
    origin: runmat_execution::FunctionBindingOrigin,
) -> Result<Option<runmat_types::ClassMethodOwner>, RuntimeError> {
    let body = registry.get(function).ok_or_else(|| {
        build_runtime_error("admitted constructor lacks its compiled body")
            .with_identifier("RunMat:ConstructorOwnerInvalid")
            .build()
    })?;
    let Some(owner) = body.class_method_owner.as_ref() else {
        return Ok(None);
    };
    if owner.role != runmat_types::ClassMethodRole::Constructor {
        return Ok(None);
    }
    if owner.is_static || body.function != function || body.binding_origin != Some(origin) {
        return Err(
            build_runtime_error("admitted constructor owner disagrees with its binding")
                .with_identifier("RunMat:ConstructorOwnerInvalid")
                .build(),
        );
    }
    Ok(Some(owner.clone()))
}

#[cfg(test)]
mod source_selection_tests {
    use super::*;
    use runmat_runtime::user_functions::DynamicFunctionLoadPhase;
    use runmat_types::{ClassIdentity, ClassMethodOwner, ClassMethodRole, MethodName};

    #[test]
    fn registered_source_requires_the_exact_nonstatic_constructor_owner() {
        let requested = ClassIdentity::new("SourceCtor").expect("class identity");
        let phase = DynamicFunctionLoadPhase::RegisteredConstructorSource(requested.clone());
        let owner = ClassMethodOwner {
            declaring_class: requested.clone(),
            method: MethodName::from("SourceCtor"),
            is_static: false,
            role: ClassMethodRole::Constructor,
        };
        assert!(require_requested_source_constructor(&phase, Some(&owner)).is_ok());
        for other in [
            None,
            Some(ClassMethodOwner {
                declaring_class: ClassIdentity::new("Other").expect("class identity"),
                ..owner.clone()
            }),
            Some(ClassMethodOwner {
                role: ClassMethodRole::Ordinary,
                ..owner.clone()
            }),
            Some(ClassMethodOwner {
                is_static: true,
                ..owner.clone()
            }),
        ] {
            let error = require_requested_source_constructor(&phase, other.as_ref())
                .expect_err("unrelated source cannot shadow registered class");
            assert_eq!(error.identifier(), Some("RunMat:ConstructorSourceMismatch"));
        }
        assert!(require_requested_source_constructor(
            &DynamicFunctionLoadPhase::AfterSemantic,
            None,
        )
        .is_ok());
    }

    #[test]
    fn package_source_classdef_is_qualified_only_after_exact_declaration_check() {
        let phase = DynamicFunctionLoadPhase::RegisteredConstructorSource(
            ClassIdentity::new("pkg.SeedDerived").expect("class identity"),
        );
        let mut source = runmat_parser::parse_with_options(
            "classdef SeedDerived < handle\n methods\n function obj = SeedDerived()\n end\n end\nend",
            runmat_parser::ParserOptions::default(),
        )
        .expect("package class source");
        qualify_requested_source_classdef(&phase, &mut source.body)
            .expect("selected package class source");
        assert!(matches!(
            source.body.as_slice(),
            [runmat_parser::Stmt::ClassDef { name, .. }] if name == "pkg.SeedDerived"
        ));

        let mut unrelated = runmat_parser::parse_with_options(
            "classdef Other < handle\nend",
            runmat_parser::ParserOptions::default(),
        )
        .expect("unrelated class source");
        let error = qualify_requested_source_classdef(&phase, &mut unrelated.body)
            .expect_err("unrelated declaration cannot inherit selected package identity");
        assert_eq!(error.identifier(), Some("RunMat:ConstructorSourceMismatch"));
    }
}
