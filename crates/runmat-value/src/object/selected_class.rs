use std::collections::{HashMap, HashSet};

use runmat_types::{
    ClassIdentity, ClassMethodOwner, ClassMethodRole, EventDeclaration, MemberAccess, MemberName,
    MethodName,
};
use std::ops::Deref;
use std::sync::Arc;

use crate::{BoundFunctionBinding, IntValue, StringElement, Value};

mod lineage;
use lineage::selected_lineage;

/// Receiver-owned declaration facts. Ordinary methods pair these facts with
/// separately issued call bindings. A constructor display record carries
/// only the declaration, never an invocation capability.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectedReceiverMethodDeclaration {
    pub display: Option<runmat_types::DisplayAttributeFacts>,
    pub owner: ClassMethodOwner,
    pub is_abstract: bool,
    pub is_sealed: bool,
    pub access: MemberAccess,
    pub standard_substruct: bool,
    /// An immutable framework method, not a name to resolve in the session.
    pub host_builtin: Option<runmat_types::BuiltinId>,
}

/// What the selected product proves about its class's explicit language
/// constructor. Host static factories do not contribute a candidate.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum SelectedReceiverConstructorDisplay {
    /// No nonstatic declaration was retained. This says nothing about an
    /// implicit default constructor.
    #[default]
    Absent,
    Declared(SelectedReceiverMethodDeclaration),
    /// Older or host registrations can describe several candidates, even
    /// though a source class has only one constructor. No candidate wins.
    Ambiguous,
}

impl SelectedReceiverConstructorDisplay {
    pub fn declaration(&self) -> Option<&SelectedReceiverMethodDeclaration> {
        match self {
            Self::Declared(declaration) => Some(declaration),
            Self::Absent | Self::Ambiguous => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectedReceiverPropertyDeclaration {
    /// Restored from the current declaration, never from the MAT file.
    pub transient_default: Option<SelectedReceiverConstant>,
    pub display: Option<runmat_types::PropertyDisplayFacts>,
    pub is_static: bool,
    pub is_constant: bool,
    pub is_dependent: bool,
    pub get_access: MemberAccess,
    pub set_access: MemberAccess,
    pub constant: Option<SelectedReceiverConstant>,
}

/// A scalar initializer retained by the exact issuing class. Unlike an
/// arbitrary default Value, these literals own no GC roots or call leases.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SelectedReceiverConstant {
    DoubleBits(u64),
    Integer(IntValue),
    Logical(bool),
    Text(Arc<str>),
}

impl SelectedReceiverConstant {
    pub fn from_initializer(initializer: &Value) -> Option<Self> {
        match initializer {
            Value::Num(value) => Some(Self::DoubleBits(value.to_bits())),
            Value::Int(value) => Some(Self::Integer(value.clone())),
            Value::Bool(value) => Some(Self::Logical(*value)),
            // Share the declaration's own immutable text, without importing
            // any exact text allocation claim from a runtime value alias.
            Value::String(StringElement::Text(text)) => Some(Self::Text(text.as_str().into())),
            _ => None,
        }
    }

    pub fn to_value(&self) -> Value {
        match self {
            Self::DoubleBits(bits) => Value::Num(f64::from_bits(*bits)),
            Self::Integer(value) => Value::Int(value.clone()),
            Self::Logical(value) => Value::Bool(*value),
            Self::Text(text) => Value::string(text.as_ref()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectedReceiverClassDeclaration {
    pub inferior_classes: Vec<ClassIdentity>,
    pub display: Option<runmat_types::DisplayAttributeFacts>,
    pub is_sealed: bool,
    /// The constructor declared by this class, if present in the selected
    /// product. This is metadata only; it carries no execution binding.
    pub constructor: SelectedReceiverConstructorDisplay,
    pub direct_superclasses: Vec<ClassIdentity>,
    pub properties: HashMap<MemberName, SelectedReceiverPropertyDeclaration>,
    pub events: HashMap<MemberName, EventDeclaration>,
}

/// The canonical selected receiver declaration projection. It owns no
/// arbitrary default Values, source tables, definition leases, registry, or
/// service ports. Every copied receiver shares its selected class product's Arc.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectedReceiverDeclarations {
    class: ClassIdentity,
    is_handle_class: bool,
    is_branching: bool,
    ancestry: Vec<ClassIdentity>,
    classes: HashMap<ClassIdentity, SelectedReceiverClassDeclaration>,
    methods: HashMap<MethodName, Arc<SelectedReceiverMethodDeclaration>>,
    owner_methods: HashMap<ClassMethodOwner, Arc<SelectedReceiverMethodDeclaration>>,
}

impl SelectedReceiverDeclarations {
    pub fn new(
        class: ClassIdentity,
        is_handle_class: bool,
        ancestry: Vec<ClassIdentity>,
        classes: HashMap<ClassIdentity, SelectedReceiverClassDeclaration>,
        owner_methods: HashMap<ClassMethodOwner, Arc<SelectedReceiverMethodDeclaration>>,
    ) -> Option<Self> {
        for (class_name, declaration) in &classes {
            if declaration
                .constructor
                .declaration()
                .is_some_and(|constructor| {
                    &constructor.owner.declaring_class != class_name
                        || constructor.owner.role != ClassMethodRole::Constructor
                        || constructor.owner.is_static
                        || constructor.standard_substruct
                })
            {
                return None;
            }
            if declaration.properties.iter().any(|(name, property)| {
                (property.constant.is_some()
                    && !(property.is_static && property.is_constant && !property.is_dependent))
                    || property.display.is_some_and(|display| {
                        display.declaration_index >= declaration.properties.len()
                            || declaration.properties.iter().any(|(other_name, other)| {
                                other_name != name
                                    && other.display.is_some_and(|other| {
                                        other.declaration_index == display.declaration_index
                                    })
                            })
                    })
            }) {
                return None;
            }
        }
        let lineage = selected_lineage(&class, &classes)?;
        let authored = lineage
            .iter()
            .copied()
            .filter(|name| !name.is(runmat_types::standard::HANDLE));
        if ancestry.first() != Some(&class)
            || !authored.eq(ancestry.iter())
            || lineage
                .iter()
                .any(|name| name.is(runmat_types::standard::HANDLE))
                != is_handle_class
            || owner_methods.iter().any(|(owner, method)| {
                owner != &method.owner
                    || method.owner.role != ClassMethodRole::Ordinary
                    || !ancestry.contains(&method.owner.declaring_class)
                    || (method.host_builtin.is_some()
                        && (method.owner.is_static
                            || method.is_abstract
                            || !(method
                                .owner
                                .declaring_class
                                .is_selected_framework_method_base()
                                || runmat_types::standard::hosts_receiver_methods(
                                    &method.owner.declaring_class,
                                ))))
            })
        {
            return None;
        }
        let mut signatures = HashSet::new();
        if owner_methods
            .keys()
            .any(|owner| !signatures.insert((&owner.declaring_class, &owner.method)))
        {
            return None;
        }
        if !lineage::has_unambiguous_storage(&lineage, &classes) {
            return None;
        }
        let is_branching = lineage::has_branch_point(&lineage, &classes);
        let methods = lineage::select_methods(&lineage, &classes, &owner_methods)?;
        Some(Self {
            class,
            is_handle_class,
            is_branching,
            ancestry,
            classes,
            methods,
            owner_methods,
        })
    }

    pub fn class(&self) -> &ClassIdentity {
        &self.class
    }
    pub fn is_handle_class(&self) -> bool {
        self.is_handle_class
    }
    pub fn ancestry(&self) -> &[ClassIdentity] {
        &self.ancestry
    }
    pub fn method(&self, name: &MethodName) -> Option<&Arc<SelectedReceiverMethodDeclaration>> {
        self.method_named(name.display_name())
    }

    pub fn method_named(&self, name: &str) -> Option<&Arc<SelectedReceiverMethodDeclaration>> {
        self.methods.get(name)
    }
    pub fn methods(&self) -> &HashMap<MethodName, Arc<SelectedReceiverMethodDeclaration>> {
        &self.methods
    }
    pub fn owner_methods(
        &self,
    ) -> &HashMap<ClassMethodOwner, Arc<SelectedReceiverMethodDeclaration>> {
        &self.owner_methods
    }
    pub fn class_declarations(&self) -> &HashMap<ClassIdentity, SelectedReceiverClassDeclaration> {
        &self.classes
    }

    /// Visit the actual branch above this owner, rather than a suffix of the
    /// receiver-wide visit order. Shared definitions appear once. A legacy
    /// single-parent walk does not allocate.
    pub fn find_inheritance_branch<'a, T>(
        &'a self,
        class: &'a ClassIdentity,
        mut find: impl FnMut(&'a ClassIdentity) -> Option<T>,
    ) -> Option<T> {
        use runmat_types::standard::HANDLE;
        if !(self.ancestry.contains(class) || self.is_handle_class && class.is(HANDLE)) {
            return None;
        }
        if self.is_branching {
            return selected_lineage(class, &self.classes)?
                .into_iter()
                .find_map(find);
        }
        let mut cursor = Some(class);
        while let Some(name) = cursor {
            if let Some(found) = find(name) {
                return Some(found);
            }
            if name.is(HANDLE) {
                break;
            }
            cursor = self.classes.get(name)?.direct_superclasses.first();
        }
        None
    }

    pub fn inherits_from(&self, class: &ClassIdentity, ancestor: &ClassIdentity) -> bool {
        self.find_inheritance_branch(class, |name| (name == ancestor).then_some(()))
            .is_some()
    }

    /// Resolve within the exact requested branch. A sibling's declaration
    /// cannot be selected by changing the starting superclass.
    fn method_in_branch(
        &self,
        class: &ClassIdentity,
        name: &MethodName,
    ) -> Option<&SelectedReceiverMethodDeclaration> {
        lineage::select_method(
            class,
            &self.classes,
            self.owner_methods
                .values()
                .filter(|declaration| &declaration.owner.method == name),
        )
        .ok()?
    }
}

/// One receiver-specific execution lease paired with the shared canonical
/// method declaration. Deref exposes only immutable declaration fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectedObjectMethod {
    pub declaration: Arc<SelectedReceiverMethodDeclaration>,
    /// Exact independently issued method body. Its numeric function is never
    /// interpreted without this binding's counted definition authority.
    pub binding: Option<BoundFunctionBinding>,
}

impl Deref for SelectedObjectMethod {
    type Target = SelectedReceiverMethodDeclaration;
    fn deref(&self) -> &Self::Target {
        &self.declaration
    }
}

/// Shared by value-object copies and by handle-object GC targets. No source
/// bytes, registry, runtime port or managed Value is retained here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectedObjectClassFacts {
    declarations: Arc<SelectedReceiverDeclarations>,
    constructor: BoundFunctionBinding,
    methods: HashMap<ClassMethodOwner, SelectedObjectMethod>,
}

impl SelectedObjectClassFacts {
    pub fn new(
        declarations: Arc<SelectedReceiverDeclarations>,
        constructor: BoundFunctionBinding,
        method_bindings: HashMap<ClassMethodOwner, Option<BoundFunctionBinding>>,
    ) -> Option<Self> {
        if constructor
            .authority
            .local_lease(constructor.function)
            .is_none_or(|lease| {
                lease
                    .owner_arc()
                    .selected_receiver_declarations()
                    .is_none_or(|admitted| !Arc::ptr_eq(admitted, &declarations))
            })
            || method_bindings.len() != declarations.owner_methods().len()
            || method_bindings.iter().any(|(owner, binding)| {
                !declarations.owner_methods().contains_key(owner)
                    || (binding.is_some()
                        && declarations.owner_methods()[owner].host_builtin.is_some())
                    || binding.as_ref().is_some_and(|binding| {
                        binding.authority.local_lease(binding.function).is_none()
                            && binding.authority.portable_origin().is_none()
                    })
            })
        {
            return None;
        }
        let methods = method_bindings
            .into_iter()
            .map(|(owner, binding)| {
                let declaration = Arc::clone(
                    declarations
                        .owner_methods()
                        .get(&owner)
                        .expect("checked method"),
                );
                (
                    owner,
                    SelectedObjectMethod {
                        declaration,
                        binding,
                    },
                )
            })
            .collect();
        Some(Self {
            declarations,
            constructor,
            methods,
        })
    }

    pub fn class(&self) -> &ClassIdentity {
        self.declarations.class()
    }

    pub fn is_handle_class(&self) -> bool {
        self.declarations.is_handle_class()
    }

    pub fn constructor(&self) -> &BoundFunctionBinding {
        &self.constructor
    }

    pub fn ancestry(&self) -> &[ClassIdentity] {
        self.declarations.ancestry()
    }

    pub fn declarations(&self) -> &Arc<SelectedReceiverDeclarations> {
        &self.declarations
    }

    pub fn method(&self, name: &MethodName) -> Option<&SelectedObjectMethod> {
        self.method_named(name.display_name())
    }

    pub fn method_named(&self, name: &str) -> Option<&SelectedObjectMethod> {
        self.methods
            .get(&self.declarations.method_named(name)?.owner)
    }

    pub fn methods(&self) -> impl Iterator<Item = &SelectedObjectMethod> {
        self.declarations
            .methods()
            .values()
            .filter_map(|method| self.methods.get(&method.owner))
    }

    pub fn owner_methods(&self) -> impl Iterator<Item = &SelectedObjectMethod> {
        self.methods.values()
    }

    pub fn method_by_owner(&self, owner: &ClassMethodOwner) -> Option<&SelectedObjectMethod> {
        self.methods.get(owner)
    }

    /// Explicit superclass lookup starts at a strict ancestor of the caller,
    /// independently of the dynamic receiver's virtual method winner.
    pub fn super_method(
        &self,
        caller: &ClassIdentity,
        superclass: &ClassIdentity,
        method: &MethodName,
    ) -> Option<&SelectedObjectMethod> {
        if superclass == caller || !self.declarations.inherits_from(caller, superclass) {
            return None;
        }
        let owner = &self
            .declarations
            .method_in_branch(superclass, method)?
            .owner;
        self.methods.get(owner)
    }

    pub fn method_binding(&self, name: &MethodName) -> Option<BoundFunctionBinding> {
        self.method(name)?.binding.clone()
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;
    use std::sync::Arc;

    use super::*;
    use crate::{
        FunctionDefinitionOwner, LocalExport, ObjectInstance, ObjectPersistencePayloadKind,
        SelectedReceiverDeclarationSeal,
    };

    #[test]
    fn virtual_winners_and_explicit_super_methods_share_exact_owner_declarations() {
        let base = ClassIdentity::new("FrozenBase").unwrap();
        let derived = ClassIdentity::new("FrozenDerived").unwrap();
        let name = MethodName::from("evaluate");
        let owner = |class: &ClassIdentity| ClassMethodOwner {
            declaring_class: class.clone(),
            method: name.clone(),
            is_static: false,
            role: ClassMethodRole::Ordinary,
        };
        let base_owner = owner(&base);
        let derived_owner = owner(&derived);
        let declaration = |owner| {
            Arc::new(SelectedReceiverMethodDeclaration {
                display: None,
                owner,
                is_abstract: false,
                is_sealed: false,
                access: MemberAccess::Public,
                standard_substruct: false,
                host_builtin: None,
            })
        };
        let declarations = Arc::new(
            SelectedReceiverDeclarations::new(
                derived.clone(),
                false,
                vec![derived.clone(), base.clone()],
                HashMap::from([
                    (
                        derived.clone(),
                        SelectedReceiverClassDeclaration {
                            inferior_classes: Vec::new(),
                            display: None,
                            is_sealed: false,
                            constructor: Default::default(),
                            direct_superclasses: vec![base.clone()],
                            properties: HashMap::new(),
                            events: HashMap::new(),
                        },
                    ),
                    (
                        base.clone(),
                        SelectedReceiverClassDeclaration {
                            inferior_classes: Vec::new(),
                            display: None,
                            is_sealed: false,
                            constructor: Default::default(),
                            direct_superclasses: Vec::new(),
                            properties: HashMap::new(),
                            events: HashMap::new(),
                        },
                    ),
                ]),
                HashMap::from([
                    (base_owner.clone(), declaration(base_owner.clone())),
                    (derived_owner.clone(), declaration(derived_owner.clone())),
                ]),
            )
            .unwrap(),
        );
        let issuer = Arc::new(());
        let definition = Arc::new(FunctionDefinitionOwner::default());
        let (seal, key) = SelectedReceiverDeclarationSeal::issue();
        assert!(definition.admit_selected_receiver_seal(Arc::clone(&seal)));
        assert!(seal.fill(&key, Arc::clone(&declarations)));
        let binding = |function| {
            BoundFunctionBinding::local(
                function,
                Arc::downgrade(&issuer),
                FunctionDefinitionOwner::issue(&definition, function),
                Vec::new(),
                LocalExport::Ephemeral,
            )
        };
        let base_binding = binding(2);
        let derived_binding = binding(3);
        let facts = SelectedObjectClassFacts::new(
            Arc::clone(&declarations),
            binding(1),
            HashMap::from([
                (base_owner.clone(), Some(base_binding.clone())),
                (derived_owner.clone(), Some(derived_binding.clone())),
            ]),
        )
        .unwrap();
        assert_eq!(facts.method_binding(&name), Some(derived_binding));
        assert_eq!(facts.methods().count(), 1);
        assert_eq!(facts.owner_methods().count(), 2);
        let selected = facts.super_method(&derived, &base, &name).unwrap();
        assert_eq!(selected.binding.as_ref(), Some(&base_binding));
        assert!(Arc::ptr_eq(
            &selected.declaration,
            declarations.owner_methods().get(&base_owner).unwrap()
        ));
        assert!(facts.super_method(&derived, &derived, &name).is_none());
        assert!(facts.super_method(&base, &derived, &name).is_none());
    }

    #[test]
    fn selected_two_parent_receivers_keep_exact_methods_and_reject_ambiguous_graphs() {
        let [child, left, right, common] = [
            "Combined",
            "LeftCapability",
            "RightCapability",
            "CommonBase",
        ]
        .map(ClassIdentity::from);
        let handle = runmat_types::standard::HANDLE.owned();
        let declaration = |direct_superclasses| SelectedReceiverClassDeclaration {
            inferior_classes: Vec::new(),
            display: None,
            is_sealed: false,
            constructor: Default::default(),
            direct_superclasses,
            properties: HashMap::new(),
            events: HashMap::new(),
        };
        let classes = HashMap::from([
            (
                child.clone(),
                declaration(vec![left.clone(), right.clone()]),
            ),
            (left.clone(), declaration(vec![common.clone()])),
            (right.clone(), declaration(vec![common.clone()])),
            (common.clone(), declaration(vec![handle.clone()])),
        ]);
        let ancestry = vec![child.clone(), left.clone(), common.clone(), right.clone()];
        let method = |class: &ClassIdentity, name| {
            let owner = ClassMethodOwner {
                declaring_class: class.clone(),
                method: MethodName::from(name),
                is_static: false,
                role: ClassMethodRole::Ordinary,
            };
            (
                owner.clone(),
                Arc::new(SelectedReceiverMethodDeclaration {
                    display: None,
                    owner,
                    is_abstract: false,
                    is_sealed: false,
                    access: MemberAccess::Public,
                    standard_substruct: false,
                    host_builtin: None,
                }),
            )
        };
        let (left_owner, left_method) = method(&left, "leftOnly");
        let (right_owner, right_method) = method(&right, "rightOnly");
        let (common_owner, common_method) = method(&common, "commonFeature");
        let methods = HashMap::from([
            (left_owner.clone(), left_method),
            (right_owner.clone(), right_method),
            (common_owner.clone(), common_method),
        ]);
        let admit = |classes, methods| {
            SelectedReceiverDeclarations::new(
                child.clone(),
                true,
                ancestry.clone(),
                classes,
                methods,
            )
        };
        let declarations = Arc::new(admit(classes.clone(), methods.clone()).unwrap());
        let (seal, key) = SelectedReceiverDeclarationSeal::issue();
        let definition = Arc::new(FunctionDefinitionOwner::default());
        let issuer = Arc::new(());
        assert!(definition.admit_selected_receiver_seal(seal.clone()));
        assert!(seal.fill(&key, declarations.clone()));
        let binding = |function| {
            BoundFunctionBinding::local(
                function,
                Arc::downgrade(&issuer),
                FunctionDefinitionOwner::issue(&definition, function),
                Vec::new(),
                LocalExport::Ephemeral,
            )
        };
        let facts = SelectedObjectClassFacts::new(
            declarations.clone(),
            binding(1),
            HashMap::from([
                (left_owner.clone(), Some(binding(2))),
                (right_owner.clone(), Some(binding(3))),
                (common_owner.clone(), Some(binding(4))),
            ]),
        )
        .unwrap();
        assert_eq!(facts.ancestry(), ancestry.as_slice());
        assert!(declarations.inherits_from(&child, &left));
        assert!(declarations.inherits_from(&child, &right));
        assert!(declarations.inherits_from(&right, &handle));
        assert!(!declarations.inherits_from(&left, &right));
        assert_eq!(facts.methods().count(), 3);
        assert_eq!(facts.method(&left_owner.method).unwrap().owner, left_owner);
        assert_eq!(
            facts.method(&right_owner.method).unwrap().owner,
            right_owner
        );
        assert_eq!(
            facts
                .super_method(&child, &right, &common_owner.method)
                .unwrap()
                .owner,
            common_owner,
        );
        assert!(facts
            .super_method(&left, &right, &right_owner.method)
            .is_none());
        assert!(facts
            .super_method(&child, &common, &right_owner.method)
            .is_none());

        let mut ambiguous = methods.clone();
        let (same_name, other_owner) = method(&right, "leftOnly");
        ambiguous.insert(same_name, other_owner);
        assert!(admit(classes.clone(), ambiguous.clone()).is_none());
        Arc::make_mut(ambiguous.get_mut(&left_owner).unwrap()).is_sealed = true;
        let sealed_method = admit(classes.clone(), ambiguous.clone()).unwrap();
        assert_eq!(
            sealed_method.method(&left_owner.method).unwrap().owner,
            left_owner
        );
        let (override_owner, override_method) = method(&child, "leftOnly");
        ambiguous.insert(override_owner, override_method);
        assert!(admit(classes.clone(), ambiguous).is_none());
        let mut sealed_class = classes.clone();
        sealed_class.get_mut(&right).unwrap().is_sealed = true;
        assert!(admit(sealed_class, methods.clone()).is_none());
        let mut cyclic = classes.clone();
        cyclic
            .get_mut(&common)
            .unwrap()
            .direct_superclasses
            .push(child.clone());
        assert!(admit(cyclic, methods.clone()).is_none());
        let mut duplicate = classes;
        duplicate
            .get_mut(&child)
            .unwrap()
            .direct_superclasses
            .push(right);
        assert!(admit(duplicate, methods).is_none());
    }

    #[test]
    fn selected_receiver_copies_share_facts_without_reclassifying_plain_objects() {
        let layout = crate::BootstrappedValueClass::MatlabRelease;
        let class = layout.identity().owned();
        let issuer = Arc::new(());
        let definition = Arc::new(FunctionDefinitionOwner::default());
        let constructor = BoundFunctionBinding::local(
            1,
            Arc::downgrade(&issuer),
            FunctionDefinitionOwner::issue(&definition, 1),
            Vec::new(),
            LocalExport::Ephemeral,
        );
        let declarations = Arc::new(
            SelectedReceiverDeclarations::new(
                class.clone(),
                false,
                vec![class.clone()],
                HashMap::from([(
                    class.clone(),
                    SelectedReceiverClassDeclaration {
                        inferior_classes: Vec::new(),
                        display: None,
                        is_sealed: false,
                        constructor: Default::default(),
                        direct_superclasses: Vec::new(),
                        properties: HashMap::new(),
                        events: HashMap::new(),
                    },
                )]),
                HashMap::new(),
            )
            .expect("selected declarations"),
        );
        let (seal, key) = SelectedReceiverDeclarationSeal::issue();
        assert!(definition.admit_selected_receiver_seal(Arc::clone(&seal)));
        assert!(seal.fill(&key, Arc::clone(&declarations)));
        let (replacement, _) = SelectedReceiverDeclarationSeal::issue();
        assert!(!definition.admit_selected_receiver_seal(replacement));
        let forged_same_content = Arc::new(declarations.as_ref().clone());
        assert!(SelectedObjectClassFacts::new(
            forged_same_content,
            constructor.clone(),
            HashMap::new(),
        )
        .is_none());
        let facts = Rc::new(
            SelectedObjectClassFacts::new(declarations, constructor, HashMap::new())
                .expect("typed facts"),
        );
        let selected = ObjectInstance::new(class.clone())
            .with_selected_class(Rc::clone(&facts))
            .expect("selected receiver");
        let copied = selected.clone();
        assert!(Rc::ptr_eq(
            selected.selected_class().expect("selected facts"),
            copied.selected_class().expect("copied facts")
        ));
        assert_eq!(
            selected.persistence_payload_kind(),
            ObjectPersistencePayloadKind::SelectedClass
        );
        assert_eq!(
            ObjectInstance::new(class.clone()).persistence_payload_kind(),
            ObjectPersistencePayloadKind::PlainValue
        );
        let mut canonical =
            ObjectInstance::new(class.clone()).with_bootstrapped_value_class(layout);
        assert!(!canonical.try_attach_selected_class(Rc::clone(&facts)));
        assert_eq!(canonical.bootstrapped_value_class(), Some(layout));
        assert!(canonical.selected_class().is_none());
        let mut attached = ObjectInstance::new(class);
        assert!(attached.try_attach_selected_class(Rc::clone(&facts)));
        assert!(Rc::ptr_eq(
            attached.selected_class().expect("attached facts"),
            &facts
        ));
        assert!(!attached.try_attach_selected_class(Rc::clone(&facts)));
        let mut different = ObjectInstance::new("DifferentClass");
        assert!(!different.try_attach_selected_class(facts));
        assert!(different.selected_class().is_none());
    }
}
