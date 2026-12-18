//! Atomic checked class publication shared by VM and standalone native hosts.

use super::{
    ClassRegistryRevision, DirectSuperclasses, RegisteredRuntimeClass, RuntimeClass,
    RuntimeClassState,
};
use runmat_types::ClassIdentity;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

#[path = "registration/preflight.rs"]
mod preflight;

pub struct CheckedClassRegistration<P = Option<ClassIdentity>> {
    pub class: RuntimeClass<P>,
    /// Exact executable-method bindings. Empty for ordinary source/builtin
    /// registration, whose existing method resolution remains unchanged.
    pub method_bindings:
        std::collections::HashMap<runmat_types::MethodName, runmat_value::BoundFunctionBinding>,
    pub is_sealed: bool,
    pub is_abstract: bool,
    pub enumerations: Vec<runmat_types::EnumerationDeclaration>,
}

impl<P: Into<DirectSuperclasses>> CheckedClassRegistration<P> {
    fn into_registered(self) -> CheckedClassRegistration<DirectSuperclasses> {
        CheckedClassRegistration {
            class: self.class.into_registered(),
            method_bindings: self.method_bindings,
            is_sealed: self.is_sealed,
            is_abstract: self.is_abstract,
            enumerations: self.enumerations,
        }
    }
}

pub fn register_checked_class(
    class: RuntimeClass,
    is_sealed: bool,
    is_abstract: bool,
    enumerations: Vec<runmat_types::EnumerationDeclaration>,
) -> Result<(), crate::RuntimeError> {
    register_checked_classes(vec![CheckedClassRegistration {
        class,
        method_bindings: std::collections::HashMap::new(),
        is_sealed,
        is_abstract,
        enumerations,
    }])
}

/// Stage the entire proposed inheritance graph against one registry snapshot.
/// No declaration becomes observable if any member of the batch is invalid.
pub fn register_checked_classes(
    classes: Vec<CheckedClassRegistration<impl Into<DirectSuperclasses>>>,
) -> Result<(), crate::RuntimeError> {
    register_classes(classes, preflight::ParentAdmission::Closed)
}

/// Publish source declarations without claiming that every external parent is
/// executable now. Constructor admission uses the closed variant above.
pub fn register_open_class_declarations(
    classes: Vec<CheckedClassRegistration<impl Into<DirectSuperclasses>>>,
) -> Result<(), crate::RuntimeError> {
    register_classes(classes, preflight::ParentAdmission::Open)
}

/// Validate a complete selected product without publishing it into the
/// session's mutable current-class registry. Older retained constructors can
/// then carry these exact defaults/access facts across sibling suspension.
pub fn prepare_selected_class_projection(
    classes: Vec<CheckedClassRegistration<impl Into<DirectSuperclasses>>>,
) -> Result<std::rc::Rc<super::SelectedClassProjection>, crate::RuntimeError> {
    static NEXT_SELECTED_GENERATION: AtomicU64 = AtomicU64::new(1);
    let _input_roots =
        crate::execution::RootedValueLease::for_values(classes.iter().flat_map(|registration| {
            registration
                .class
                .properties
                .values()
                .filter_map(|property| property.default_value.as_ref())
        }))
        .map_err(|error| error.into_runtime_error())?;
    let mut proposed = BTreeMap::new();
    let mut test_bases = std::collections::BTreeSet::new();
    for registration in classes {
        let registration = registration.into_registered();
        validate_method_bindings(&registration)?;
        use runmat_types::standard::{is_test_case_base, TEST_CASE_BASES, UNIT_TEST_CASE};
        if is_test_case_base(registration.class.name.display_name()) {
            return Err(error(
                "RunMat:ClassProductInvalid",
                "a selected source cannot replace the framework TestCase declaration",
            ));
        }
        for base in TEST_CASE_BASES {
            if registration
                .class
                .parent
                .names
                .iter()
                .any(|parent| parent.is(base))
            {
                test_bases.insert(UNIT_TEST_CASE);
                test_bases.insert(base);
            }
        }
        if proposed
            .insert(registration.class.name.clone(), registration)
            .is_some()
        {
            return Err(error(
                "RunMat:ClassDuplicate",
                "class batch repeats a declaration",
            ));
        }
    }
    for base in test_bases {
        let class = crate::testing::selected_test_case_class(base).into_registered();
        proposed.insert(
            class.name.clone(),
            CheckedClassRegistration {
                class,
                method_bindings: Default::default(),
                is_sealed: false,
                is_abstract: false,
                enumerations: Vec::new(),
            },
        );
    }
    add_staged_plugin_bases(&mut proposed)?;
    // Builtin classes are the only external ancestry admitted here. A
    // selected custom parent must be in the same exact product projection.
    let baseline = RuntimeClassState::default();
    let order = preflight::validate(&proposed, &baseline, preflight::ParentAdmission::Closed)?;
    let generation =
        ClassRegistryRevision::Selected(NEXT_SELECTED_GENERATION.fetch_add(1, Ordering::Relaxed));
    let mut classes = std::collections::HashMap::new();
    let mut method_bindings = std::collections::HashMap::new();
    let mut sealed = std::collections::HashSet::new();
    let mut abstract_classes = std::collections::HashSet::new();
    let mut enumerations = std::collections::HashMap::new();
    for name in order {
        let registration = proposed
            .remove(&name)
            .expect("selected preflight returned only proposed classes");
        let class = registration.class;
        method_bindings.extend(super::bind_methods_for_class_with_ownership(
            &class,
            generation,
            Some(&registration.method_bindings),
            name.is_selected_framework_method_base(),
        ));
        if registration.is_sealed {
            sealed.insert(name.clone());
        }
        if registration.is_abstract {
            abstract_classes.insert(name.clone());
        }
        enumerations.insert(
            name.clone(),
            registration.enumerations.into_iter().collect(),
        );
        classes.insert(name, class);
    }
    // Closed preflight proved each external parent against the immutable
    // standard baseline. Retain those exact builtin declarations in this
    // product too: receiver metadata must not consult a later ambient class
    // registry when walking, for example, Base -> dynamicprops -> handle.
    let mut builtin_ancestors = std::collections::HashMap::new();
    for class in classes.values() {
        let branch = super::lineage::walk(&class.name, |name| {
            classes.get(name).or_else(|| baseline.classes.get(name))
        });
        if branch.missing {
            return Err(error(
                "RunMat:ClassParentMissing",
                "selected class ancestry is outside its checked product",
            ));
        }
        for ancestor in branch
            .initialization
            .into_iter()
            .filter(|entry| !classes.contains_key(&entry.name))
        {
            builtin_ancestors
                .entry(ancestor.name.clone())
                .or_insert_with(|| ancestor.clone());
            super::set_membership(
                &mut sealed,
                &ancestor.name,
                baseline.sealed.contains(&ancestor.name),
            );
            super::set_membership(
                &mut abstract_classes,
                &ancestor.name,
                baseline.abstract_classes.contains(&ancestor.name),
            );
        }
    }
    method_bindings.extend(
        baseline
            .method_bindings
            .iter()
            .filter(|((owner, _), _)| builtin_ancestors.contains_key(owner))
            .map(|(identity, binding)| {
                let mut binding = binding.clone();
                binding.registry_generation = generation;
                (identity.clone(), binding)
            }),
    );
    classes.extend(builtin_ancestors);
    Ok(std::rc::Rc::new(super::SelectedClassProjection::new(
        classes,
        method_bindings,
        sealed,
        abstract_classes,
        enumerations,
        generation,
    )?))
}

fn register_classes(
    classes: Vec<CheckedClassRegistration<impl Into<DirectSuperclasses>>>,
    parent_admission: preflight::ParentAdmission,
) -> Result<(), crate::RuntimeError> {
    if classes.is_empty() {
        return Ok(());
    }
    let _default_roots =
        crate::execution::RootedValueLease::for_values(classes.iter().flat_map(|registration| {
            registration
                .class
                .properties
                .values()
                .filter_map(|property| property.default_value.as_ref())
        }))
        .map_err(|error| error.into_runtime_error())?;
    let mut proposed = BTreeMap::new();
    for registration in classes {
        let registration = registration.into_registered();
        validate_method_bindings(&registration)?;
        if proposed
            .insert(registration.class.name.clone(), registration)
            .is_some()
        {
            return Err(error(
                "RunMat:ClassDuplicate",
                "class batch repeats a declaration",
            ));
        }
    }
    // Register the existing retained-value visitor before transferring any
    // default into the live state. The temporary lease spans the entire move.
    for registration in proposed.values() {
        super::retained::note_default_roots(&registration.class);
    }
    let retired = super::with_state_mut(|state| {
        if matches!(parent_admission, preflight::ParentAdmission::Closed) {
            add_staged_plugin_bases(&mut proposed)?;
        }
        let order = preflight::validate(&proposed, state, parent_admission)?;
        let mut retired = Vec::with_capacity(order.len());
        for name in order {
            state.builtin_issuances.remove(&name);
            let registration = proposed
                .remove(&name)
                .expect("preflight returned only proposed classes");
            let class = registration.class;
            state.generation = state.generation.wrapping_add(1).max(1);
            let bindings = super::bind_methods_for_class_with(
                &class,
                ClassRegistryRevision::Current(state.generation),
                Some(&registration.method_bindings),
            )
            .collect::<Vec<_>>();
            state.method_bindings.retain(|(owner, _), _| owner != &name);
            state.method_bindings.extend(bindings);
            if let Some(previous) = state.classes.insert(name.clone(), class) {
                retired.push(previous);
            }
            super::set_membership(&mut state.sealed, &name, registration.is_sealed);
            super::set_membership(&mut state.abstract_classes, &name, registration.is_abstract);
            state
                .enumerations
                .insert(name, registration.enumerations.into_iter().collect());
        }
        Ok::<_, crate::RuntimeError>(retired)
    })?;
    drop(retired);
    Ok(())
}

fn staged_plugin_base_identities() -> [runmat_types::StaticClassIdentity; 2] {
    use runmat_types::standard::*;
    [UNIT_TEST_RUNNER_PLUGIN, UNIT_TEST_PARALLELIZABLE]
}

fn staged_plugin_parents(identity: runmat_types::StaticClassIdentity) -> DirectSuperclasses {
    use runmat_types::standard::*;
    if identity == UNIT_TEST_PARALLELIZABLE {
        DirectSuperclasses {
            names: Vec::new(),
            handle_compatible: Some(true),
            inferior_classes: Vec::new(),
        }
    } else {
        DirectSuperclasses {
            names: vec![HANDLE.owned()],
            handle_compatible: None,
            inferior_classes: Vec::new(),
        }
    }
}

/// The compiled multi-parent product can retain the two framework superclass
/// declarations and the protected communication methods. Ordinary one-parent
/// products do not enter this staged route.
fn add_staged_plugin_bases(
    proposed: &mut BTreeMap<ClassIdentity, CheckedClassRegistration<DirectSuperclasses>>,
) -> Result<(), crate::RuntimeError> {
    use runmat_types::standard::UNIT_TEST_PARALLELIZABLE;
    let staged = proposed.values().any(|reg| {
        reg.class.parent.names.len() > 1
            && reg
                .class
                .parent
                .names
                .iter()
                .any(|name| name.is(UNIT_TEST_PARALLELIZABLE))
    });
    if !staged {
        return Ok(());
    }
    for identity in staged_plugin_base_identities() {
        if proposed.contains_key(&identity.owned()) {
            return Err(error(
                "RunMat:ClassProductInvalid",
                "a selected source cannot replace a framework plugin superclass",
            ));
        }
        let name = identity.owned();
        let methods = if identity == UNIT_TEST_PARALLELIZABLE {
            [
                ("storeIn", runmat_builtins::STAGED_TEST_PLUGIN_STORE),
                ("retrieveFrom", runmat_builtins::STAGED_TEST_PLUGIN_RETRIEVE),
            ]
            .into_iter()
            .map(|(name, builtin)| {
                let name = runmat_types::MethodName::from(name);
                (
                    name.clone(),
                    super::RuntimeMethod {
                        display: None,
                        name,
                        role: runmat_types::ClassMethodRole::Ordinary,
                        is_static: false,
                        is_abstract: false,
                        is_sealed: true,
                        access: runmat_types::MemberAccess::Protected,
                        function_name: builtin.into(),
                        implicit_class_argument: None,
                    },
                )
            })
            .collect()
        } else {
            Default::default()
        };
        proposed.insert(
            name.clone(),
            CheckedClassRegistration {
                class: RuntimeClass {
                    name,
                    parent: staged_plugin_parents(identity),
                    display: None,
                    properties: Default::default(),
                    events: Default::default(),
                    methods,
                },
                is_abstract: true,
                is_sealed: false,
                method_bindings: Default::default(),
                enumerations: Default::default(),
            },
        );
    }
    Ok(())
}

/// Legacy host publication still accepts its original one-parent input. If
/// it would replace an ancestor of a checked graph, use the same preflight
/// before changing anything. Existing unrelated legacy declarations retain
/// their original registration behavior.
pub(super) fn validate_legacy_replacement(
    state: &RuntimeClassState,
    class: &RegisteredRuntimeClass,
    is_sealed: bool,
    is_abstract: bool,
) -> Result<(), crate::RuntimeError> {
    let affects_checked_edges = state
        .classes
        .values()
        .filter(|entry| entry.parent.names.len() > 1 || entry.parent.handle_compatible.is_some())
        .any(|entry| {
            super::lineage::walk(&entry.name, |name| state.classes.get(name))
                .ordered
                .contains(&&class.name)
        });
    if !affects_checked_edges {
        return Ok(());
    }
    let proposed = BTreeMap::from([(
        class.name.clone(),
        CheckedClassRegistration {
            class: class.clone(),
            method_bindings: Default::default(),
            is_sealed,
            is_abstract,
            enumerations: Default::default(),
        },
    )]);
    preflight::validate(&proposed, state, preflight::ParentAdmission::Closed)?;
    Ok(())
}

fn validate_method_bindings(
    registration: &CheckedClassRegistration<DirectSuperclasses>,
) -> Result<(), crate::RuntimeError> {
    if registration
        .class
        .methods
        .iter()
        .any(|(name, method)| name != &method.name)
    {
        return Err(error(
            "RunMat:ClassMethodBinding",
            "declared method name differs from its owner key",
        ));
    }
    let properties = &registration.class.properties;
    if properties.iter().any(|(name, property)| {
        property.display.is_some_and(|display| {
            name != &property.name
                || display.declaration_index >= properties.len()
                || properties.iter().any(|(other_name, other)| {
                    other_name != name
                        && other.display.is_some_and(|other| {
                            other.declaration_index == display.declaration_index
                        })
                })
        })
    }) {
        return Err(error(
            "RunMat:ClassDisplayMetadataInvalid",
            "class property display positions differ from its declaration",
        ));
    }
    if registration
        .method_bindings
        .iter()
        .any(|(method, binding)| {
            if !registration.class.methods.contains_key(method) {
                return true;
            }
            let issued = match &binding.authority {
                runmat_value::BoundFunctionAuthority::Portable { origin } => Some(*origin),
                runmat_value::BoundFunctionAuthority::SelectedNative { origin, lease }
                    if lease.is_live()
                        && lease.origin() == *origin
                        && lease.compiled_function().0 == binding.function =>
                {
                    Some(*origin)
                }
                _ => None,
            };
            issued.is_none_or(|origin| {
                // The portable ordinal is not the local compiler coordinate.
                // Resolve through the invocation's already-issued source facts,
                // not a class/name resolver (the class batch is not published).
                crate::user_functions::resolve_binding_origin_binding(origin)
                    .is_none_or(|issued| issued != *binding)
            })
        })
    {
        return Err(error(
            "RunMat:ClassMethodBinding",
            "exact method binding has no declared method or live issued authority",
        ));
    }
    Ok(())
}
fn error(identifier: &str, message: &str) -> crate::RuntimeError {
    crate::runtime_error::semantic_error(identifier, message)
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, rc::Rc};

    use super::*;

    fn class(name: &str, parent: Option<ClassIdentity>) -> RuntimeClass {
        RuntimeClass {
            display: None,
            name: ClassIdentity::new(name).expect("class identity"),
            parent,
            properties: HashMap::new(),
            methods: HashMap::new(),
            events: HashMap::new(),
        }
    }

    fn checked<P>(class: RuntimeClass<P>, is_sealed: bool) -> CheckedClassRegistration<P> {
        CheckedClassRegistration {
            class,
            method_bindings: std::collections::HashMap::new(),
            is_sealed,
            is_abstract: false,
            enumerations: Vec::new(),
        }
    }

    #[test]
    fn empty_batch_keeps_the_current_registry_generation() {
        let runtime = crate::context::RuntimeContext::new(Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let _scope = runtime.enter();
        let generation = super::super::class_registry_generation();
        register_checked_classes(Vec::<CheckedClassRegistration>::new())
            .expect("empty selected metadata");
        assert_eq!(super::super::class_registry_generation(), generation);
    }

    #[test]
    fn later_sealed_parent_rejection_publishes_no_class() {
        let runtime = crate::context::RuntimeContext::new(Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let _scope = runtime.enter();
        let base = ClassIdentity::new("BatchBase").expect("base");
        let child = ClassIdentity::new("BatchChild").expect("child");
        let generation = super::super::class_registry_generation();
        assert!(register_checked_classes(vec![
            checked(class("BatchChild", Some(base.clone())), false),
            checked(class("BatchBase", None), true),
        ])
        .is_err());
        assert_eq!(super::super::class_registry_generation(), generation);
        assert!(super::super::get_class(&base).is_none());
        assert!(super::super::get_class(&child).is_none());
    }

    #[test]
    fn later_cycle_rejection_publishes_no_class() {
        let runtime = crate::context::RuntimeContext::new(Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let _scope = runtime.enter();
        let base = ClassIdentity::new("CycleBase").expect("base");
        let child = ClassIdentity::new("CycleChild").expect("child");
        let generation = super::super::class_registry_generation();
        assert!(register_checked_classes(vec![
            checked(class("CycleBase", Some(child.clone())), false),
            checked(class("CycleChild", Some(base.clone())), false),
        ])
        .is_err());
        assert_eq!(super::super::class_registry_generation(), generation);
        assert!(super::super::get_class(&base).is_none());
        assert!(super::super::get_class(&child).is_none());
    }

    #[test]
    fn child_before_parent_commits_one_checked_batch() {
        let runtime = crate::context::RuntimeContext::new(Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let _scope = runtime.enter();
        let base = ClassIdentity::new("OrderedBase").expect("base");
        let child = ClassIdentity::new("OrderedChild").expect("child");
        register_checked_classes(vec![
            checked(class("OrderedChild", Some(base.clone())), false),
            checked(class("OrderedBase", None), false),
        ])
        .expect("complete graph");
        assert_eq!(
            super::super::get_class(&child).and_then(|class| class.parent.names.into_iter().next()),
            Some(base.clone())
        );
        assert!(super::super::get_class(&base).is_some());
    }

    #[test]
    fn checked_two_parent_defaults_keep_exact_selected_and_mutable_owners() {
        use runmat_types::{
            standard::HANDLE, ClassMethodRole, MemberAccess, MemberName, MethodName,
        };
        use runmat_value::Value;

        let runtime = crate::context::RuntimeContext::new(Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let _scope = runtime.enter();
        let [child, left, right, shared] =
            ["TypedChild", "TypedHandle", "TypedMixin", "SharedDefaults"].map(ClassIdentity::from);
        let definition = |name: &ClassIdentity, parents, compatibility, property, default| {
            let property = MemberName::from(property);
            RuntimeClass {
                name: name.clone(),
                parent: DirectSuperclasses {
                    names: parents,
                    handle_compatible: compatibility,
                    inferior_classes: Vec::new(),
                },
                display: None,
                properties: HashMap::from([(
                    property.clone(),
                    super::super::RuntimeProperty {
                        display: None,
                        name: property,
                        is_static: false,
                        is_constant: false,
                        is_dependent: false,
                        get_access: MemberAccess::Protected,
                        set_access: MemberAccess::Protected,
                        default_value: Some(Value::Num(default)),
                    },
                )]),
                methods: HashMap::new(),
                events: HashMap::new(),
            }
        };
        let batch = |mixin_compatible| {
            let mut right_class = definition(
                &right,
                vec![shared.clone()],
                mixin_compatible,
                "rightValue",
                3.0,
            );
            let method = MethodName::from("fromRight");
            right_class.methods.insert(
                method.clone(),
                super::super::RuntimeMethod {
                    display: None,
                    name: method,
                    role: ClassMethodRole::Ordinary,
                    is_static: false,
                    is_abstract: false,
                    is_sealed: false,
                    access: MemberAccess::Protected,
                    function_name: "fromRight".into(),
                    implicit_class_argument: None,
                },
            );
            vec![
                checked(
                    definition(
                        &child,
                        vec![left.clone(), right.clone()],
                        None,
                        "ownValue",
                        4.0,
                    ),
                    false,
                ),
                checked(
                    definition(
                        &left,
                        vec![HANDLE.owned(), shared.clone()],
                        None,
                        "leftValue",
                        2.0,
                    ),
                    false,
                ),
                checked(right_class, false),
                checked(
                    definition(&shared, Vec::new(), Some(true), "sharedValue", 1.0),
                    false,
                ),
            ]
        };
        let generation = super::super::class_registry_generation();
        assert!(
            register_checked_classes(batch(None)).is_err(),
            "compatibility is not inherited"
        );
        let mut explicitly_incompatible = batch(Some(true));
        explicitly_incompatible[0].class.parent.handle_compatible = Some(false);
        assert!(register_checked_classes(explicitly_incompatible).is_err());
        assert_eq!(super::super::class_registry_generation(), generation);
        assert!(super::super::get_class(&child).is_none());

        let selected = prepare_selected_class_projection(batch(Some(true))).unwrap();
        let facts = selected.receiver_declarations(&child).unwrap();
        assert!(facts.is_handle_class());
        assert!(facts.inherits_from(&child, &left));
        assert!(facts.inherits_from(&child, &right));
        assert!(!facts.inherits_from(&left, &right));
        assert_eq!(
            facts
                .ancestry()
                .iter()
                .filter(|owner| *owner == &shared)
                .count(),
            1
        );
        let method = MethodName::from("fromRight");
        assert_eq!(facts.method(&method).unwrap().owner.declaring_class, right);
        assert!(!selected.receiver_is_handle_class(&right).unwrap());
        let check_defaults = || {
            let value =
                futures::executor::block_on(crate::create_class_object(child.to_string())).unwrap();
            let Value::HandleObject(handle) = value else {
                panic!("combined class must retain handle identity");
            };
            runmat_gc::gc_with_value(&handle.target, |value| {
                let Value::Object(value) = value else {
                    panic!("expected live selected object target");
                };
                for (name, number) in [
                    ("sharedValue", 1.0),
                    ("leftValue", 2.0),
                    ("rightValue", 3.0),
                    ("ownValue", 4.0),
                ] {
                    assert_eq!(value.property(name), Some(&Value::Num(number)));
                }
            })
            .unwrap();
        };
        {
            let _selected = runtime
                .clone()
                .with_selected_class_projection(selected)
                .enter();
            assert_eq!(
                super::super::lookup_bound_method(&child, &method)
                    .unwrap()
                    .declaring_class,
                right
            );
            check_defaults();
        }
        assert!(
            super::super::get_class(&child).is_none(),
            "projection cannot publish current classes"
        );
        register_checked_classes(batch(Some(true))).unwrap();
        let invalid_replacement = class("TypedMixin", Some(shared.clone())).into_registered();
        assert!(
            super::super::with_state(|state| {
                validate_legacy_replacement(state, &invalid_replacement, false, false)
            })
            .is_err(),
            "legacy replacement cannot remove a live compatibility grant"
        );
        assert_eq!(
            super::super::lookup_property(&child, &MemberName::from("rightValue"))
                .unwrap()
                .1,
            right
        );
        assert!(super::super::is_class_or_subclass(&child, &right));
        check_defaults();
    }

    #[test]
    fn replacing_existing_parent_cannot_close_a_mixed_cycle() {
        let runtime = crate::context::RuntimeContext::new(Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let _scope = runtime.enter();
        let base = ClassIdentity::new("MixedCycleBase").expect("base");
        let child = ClassIdentity::new("MixedCycleChild").expect("child");
        register_checked_classes(vec![
            checked(class("MixedCycleBase", None), false),
            checked(class("MixedCycleChild", Some(base.clone())), false),
        ])
        .expect("initial graph");
        let generation = super::super::class_registry_generation();
        assert!(
            register_checked_class(class("MixedCycleBase", Some(child)), false, false, vec![])
                .is_err()
        );
        assert_eq!(super::super::class_registry_generation(), generation);
        assert_eq!(
            super::super::get_class(&base).and_then(|class| class.parent.names.into_iter().next()),
            None
        );
    }
}

#[cfg(test)]
#[path = "registration/open_tests.rs"]
mod open_tests;
