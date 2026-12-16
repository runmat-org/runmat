//! Immutable class ancestry for one exact selected constructor invocation.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use runmat_types::{
    ClassIdentity, ClassMethodOwner, ClassMethodRole, EventDeclaration, MemberAccess, MemberName,
    MethodName,
};

use super::{
    lineage, BoundRuntimeMethod, ClassRegistryRevision, RegisteredRuntimeClass, RuntimeProperty,
};

// Numeric subclasses store scalar data in the payload slot. The selected
// declaration remains the sole source of dispatch authority.
pub(crate) fn compatible_payload(
    object: &runmat_value::ObjectInstance,
    declarations: &runmat_value::SelectedReceiverDeclarations,
) -> bool {
    use runmat_types::standard::{DOUBLE, INT32, INT8, LOGICAL};
    !object.has_native_payload()
        || (!declarations.is_handle_class()
            && object.numeric_base().is_some()
            && declarations.ancestry().iter().any(|owner| {
                declarations.class_declarations()[owner]
                    .direct_superclasses
                    .iter()
                    .any(|parent| {
                        [DOUBLE, INT8, INT32, LOGICAL]
                            .iter()
                            .any(|&base| parent.is(base))
                    })
            }))
}

/// Resolve one receiver's already-issued class product, never the mutable
/// same-named registry entry. The source-facts port proves the constructor's
/// counted body/source lease before this projection is used for metadata.
pub fn checked_receiver_projection(
    object: &runmat_value::ObjectInstance,
) -> Result<Option<SelectedReceiverView>, crate::RuntimeError> {
    let Some(facts) = object.selected_class() else {
        return Ok(None);
    };
    if !compatible_payload(object, facts.declarations()) || object.class_name() != facts.class() {
        return Err(crate::build_runtime_error(
            "selected receiver has conflicting object authority",
        )
        .with_identifier("RunMat:SelectedObjectInvalid")
        .build());
    }
    Ok(Some(checked_receiver_facts(facts)?))
}

pub(crate) fn checked_receiver_facts(
    facts: &Rc<runmat_value::SelectedObjectClassFacts>,
) -> Result<SelectedReceiverView, crate::RuntimeError> {
    let runtime = crate::context::legacy::active().ok_or_else(|| {
        crate::build_runtime_error("selected receiver has no issuing session")
            .with_identifier("RunMat:SelectedObjectInvalid")
            .build()
    })?;
    if !facts
        .constructor()
        .authority
        .admits_local(&runtime.session_lease())
        || facts
            .constructor()
            .authority
            .local_lease(facts.constructor().function)
            .is_none()
    {
        return Err(crate::build_runtime_error(
            "selected receiver differs from its issuing definition",
        )
        .with_identifier("RunMat:SelectedObjectInvalid")
        .build());
    }
    let admitted = facts
        .constructor()
        .authority
        .local_lease(facts.constructor().function)
        .and_then(|lease| lease.owner_arc().selected_receiver_declarations());
    if admitted.is_none_or(|declarations| !Arc::ptr_eq(declarations, facts.declarations())) {
        return Err(crate::build_runtime_error(
            "selected receiver metadata differs from its constructor definition",
        )
        .with_identifier("RunMat:SelectedObjectInvalid")
        .build());
    }
    Ok(SelectedReceiverView {
        declarations: Arc::clone(facts.declarations()),
    })
}

/// Borrowed-payload receiver metadata issued once by the exact constructor
/// product. Public reads need no mutable current registry. Non-public reads
/// additionally require the active method's identical selected declaration.
#[derive(Clone, Debug)]
pub struct SelectedReceiverView {
    declarations: Arc<runmat_value::SelectedReceiverDeclarations>,
}

impl SelectedReceiverView {
    pub fn active_product_matches(&self) -> bool {
        crate::context::legacy::active().is_some_and(|runtime| {
            runtime
                .selected_class_projection()
                .and_then(|active| active.receiver_declarations(self.declarations.class()).ok())
                .is_some_and(|admitted| Arc::ptr_eq(&admitted, &self.declarations))
        })
    }

    pub fn class_is_or_subclass(&self, class: &ClassIdentity, ancestor: &ClassIdentity) -> bool {
        self.declarations.inherits_from(class, ancestor)
    }

    pub fn receiver_property(
        &self,
        class: &ClassIdentity,
        name: &MemberName,
    ) -> Option<(
        runmat_value::SelectedReceiverPropertyDeclaration,
        ClassIdentity,
    )> {
        self.declarations.find_inheritance_branch(class, |owner| {
            if owner.is(runmat_types::standard::HANDLE) {
                return None;
            }
            let selected = self.declarations.class_declarations().get(owner)?;
            Some((selected.properties.get(name)?.clone(), owner.clone()))
        })
    }

    pub fn receiver_event(
        &self,
        class: &ClassIdentity,
        name: &MemberName,
    ) -> Option<(EventDeclaration, ClassIdentity)> {
        receiver_event(self.declarations.as_ref(), class, name)
            .map(|(event, owner)| (event.clone(), owner.clone()))
    }

    pub fn receiver_declares_method(&self, class: &ClassIdentity, name: &MethodName) -> bool {
        self.declarations.class() == class && self.declarations.method(name).is_some()
    }

    pub fn receiver_member_accessible(
        &self,
        owner: &ClassIdentity,
        access: &MemberAccess,
        caller: Option<&ClassIdentity>,
    ) -> bool {
        if access == &MemberAccess::Public {
            return true;
        }
        // A named external class runs in its own class product. Only an
        // explicitly listed caller can cross that boundary. The declaring
        // class must still match the receiver's exact declaration.
        if let (MemberAccess::Classes(classes), Some(class)) = (access, caller) {
            if class != owner && classes.contains(class) {
                return true;
            }
        }
        if !self.active_product_matches() {
            return false;
        }
        match access {
            MemberAccess::Public => true,
            MemberAccess::Private => caller == Some(owner),
            MemberAccess::Immutable => false,
            MemberAccess::Classes(_) => caller == Some(owner),
            MemberAccess::Protected => {
                caller.is_some_and(|class| self.class_is_or_subclass(class, owner))
            }
        }
    }

    pub fn declarations(&self) -> &Arc<runmat_value::SelectedReceiverDeclarations> {
        &self.declarations
    }

    /// Borrow display facts from this exact receiver and its retained ancestry.
    pub(crate) fn display_layout(
        &self,
    ) -> Result<SelectedReceiverDisplayLayout<'_>, crate::RuntimeError> {
        let declarations = self.declarations.as_ref();
        let class = declarations
            .class_declarations()
            .get(declarations.class())
            .ok_or_else(|| {
                display_metadata_unavailable("receiver class declaration is unavailable")
            })?;
        let known = |facts: Option<runmat_types::DisplayAttributeFacts>| {
            facts.is_some_and(|facts| facts.is_hidden.is_some() && facts.is_abstract.is_some())
        };
        if !known(class.display) {
            return Err(display_metadata_unavailable(
                "receiver display attributes are unknown",
            ));
        }
        Ok(SelectedReceiverDisplayLayout {
            declarations,
            class,
        })
    }

    /// Check dynamic display names against all selected class declarations,
    /// including hidden and inaccessible fields.
    pub(crate) fn declares_display_property(&self, name: &str) -> bool {
        let classes = self.declarations.class_declarations();
        self.declarations
            .ancestry()
            .iter()
            .any(|owner| classes[owner].properties.contains_key(name))
    }

    /// Borrow the exact public stored field for a default display plan. The
    /// receiver and declaration must match; this route never invokes a getter
    /// or protocol and never substitutes a missing field's default.
    pub(crate) fn stored_display_property<'a>(
        &self,
        object: &'a runmat_value::ObjectInstance,
        name: &MemberName,
        declaration: &runmat_value::SelectedReceiverPropertyDeclaration,
    ) -> Result<&'a runmat_value::Value, crate::RuntimeError> {
        let valid = object
            .selected_class()
            .is_some_and(|facts| Arc::ptr_eq(facts.declarations(), &self.declarations))
            && object.class_name() == self.declarations.class()
            && compatible_payload(object, &self.declarations)
            && !object.has_dynamic_property(name.display_name())
            && !declaration.is_dependent
            && !declaration.is_static
            && declaration.get_access == MemberAccess::Public
            && !self.declarations.methods().keys().any(|method| {
                method.display_name().strip_prefix("get.") == Some(name.display_name())
            })
            && self
                .declarations
                .ancestry()
                .iter()
                .find_map(|owner| {
                    self.declarations.class_declarations()[owner]
                        .properties
                        .get(name)
                })
                .is_some_and(|property| std::ptr::eq(property, declaration));
        if !valid {
            return Err(display_metadata_unavailable(
                "finite property values require an exact public stored member",
            ));
        }
        object.property(name.display_name()).ok_or_else(|| {
            display_metadata_unavailable("selected public stored property is unavailable")
        })
    }

    /// Report visible ancestors from the issuing class product. The
    /// intrinsic handle base terminates the sealed chain without its own
    /// authored record. A nominal registry lookup cannot fill omitted facts.
    pub(crate) fn visible_superclasses(
        &self,
    ) -> impl Iterator<Item = Result<&ClassIdentity, crate::RuntimeError>> + '_ {
        use runmat_types::standard::HANDLE;
        let ancestry = self.declarations.ancestry();
        let classes = self.declarations.class_declarations();
        let intrinsic = ancestry.iter().find_map(|name| {
            classes[name]
                .direct_superclasses
                .iter()
                .find(|name| name.is(HANDLE))
        });
        ancestry
            .iter()
            .skip(1)
            .filter_map(
                move |name| match classes[name].display.and_then(|facts| facts.is_hidden) {
                    Some(true) => None,
                    Some(false) => Some(Ok(name)),
                    None => Some(Err(display_metadata_unavailable(
                        "superclass display visibility is unknown",
                    ))),
                },
            )
            .chain(intrinsic.map(Ok))
    }
}

fn receiver_event<'a>(
    declarations: &'a runmat_value::SelectedReceiverDeclarations,
    class: &'a ClassIdentity,
    name: &MemberName,
) -> Option<(&'a EventDeclaration, &'a ClassIdentity)> {
    declarations.find_inheritance_branch(class, |owner| {
        if owner.is(runmat_types::standard::HANDLE) {
            return None;
        }
        let selected = declarations.class_declarations().get(owner)?;
        Some((selected.events.get(name)?, owner))
    })
}

/// Borrowed, port-free display facts. Use the checked property indices for
/// ordering. The method inventory retains unknown facts and has no list order.
pub(crate) struct SelectedReceiverDisplayLayout<'a> {
    declarations: &'a runmat_value::SelectedReceiverDeclarations,
    class: &'a runmat_value::SelectedReceiverClassDeclaration,
}

impl<'a> SelectedReceiverDisplayLayout<'a> {
    pub(crate) fn class(&self) -> &ClassIdentity {
        self.declarations.class()
    }

    pub(crate) fn attributes(&self) -> runmat_types::DisplayAttributeFacts {
        self.class.display.expect("validated display attributes")
    }

    pub(crate) fn properties(
        &self,
    ) -> impl Iterator<
        Item = (
            usize,
            &'a MemberName,
            &'a runmat_value::SelectedReceiverPropertyDeclaration,
        ),
    > + 'a {
        let declarations = self.declarations;
        declarations
            .ancestry()
            .iter()
            .enumerate()
            .flat_map(move |(depth, owner)| {
                // The sealed constructor verifies the entire ancestry. Only
                // the handle intrinsic can terminate outside these records.
                declarations.class_declarations()[owner]
                    .properties
                    .iter()
                    .map(move |(name, property)| (depth, name, property))
            })
    }

    pub(crate) fn is_effective_property(&self, depth: usize, name: &MemberName) -> bool {
        let classes = self.declarations.class_declarations();
        !self
            .declarations
            .ancestry()
            .iter()
            .take(depth)
            .any(|owner| classes[owner].properties.contains_key(name))
    }

    /// The exact constructor declaration in the receiver's class, with its
    /// original access and visibility. Absence does not describe MATLAB's
    /// implicit default constructor.
    #[cfg(test)]
    pub(crate) fn constructor(&self) -> &runmat_value::SelectedReceiverConstructorDisplay {
        &self.class.constructor
    }

    /// Exact Ordinary declarations only, including static/access/visibility
    /// facts. This inventory does not include constructor bindings.
    #[cfg(test)]
    pub(crate) fn ordinary_methods(
        &self,
    ) -> impl Iterator<Item = &runmat_value::SelectedReceiverMethodDeclaration> {
        self.declarations.owner_methods().values().map(Arc::as_ref)
    }

    /// Borrow the same effective declarations that drive selected method
    /// lookup. A public ancestor does not replace a private or hidden
    /// effective declaration. Constructors remain separate from dispatch.
    pub(crate) fn public_method_inventory(&self) -> SelectedPublicMethodInventory<'_> {
        SelectedPublicMethodInventory {
            declarations: self.declarations,
            constructor: &self.class.constructor,
        }
    }

    /// Public listening is sufficient for a declared event to appear; its
    /// notify access does not control display. Resolve effective membership
    /// before filtering, just like the receiver's listener lookup.
    pub(crate) fn declared_public_events(
        &self,
    ) -> impl Iterator<Item = (&EventDeclaration, &ClassIdentity)> + '_ {
        let declarations = self.declarations;
        declarations
            .ancestry()
            .iter()
            .filter(move |_| declarations.is_handle_class())
            .flat_map(move |owner| {
                declarations.class_declarations()[owner]
                    .events
                    .iter()
                    .filter_map(move |(name, event)| {
                        if event.attributes.is_hidden
                            || event.attributes.listen_access != runmat_types::EventAccess::Public
                        {
                            return None;
                        }
                        let (_, effective_owner) =
                            receiver_event(declarations, declarations.class(), name)?;
                        (owner == effective_owner).then_some((event, owner))
                    })
            })
    }

    /// Authored events do not describe the unrecorded intrinsic handle base.
    #[cfg(test)]
    pub(crate) fn event_inventory_needs_intrinsics(&self) -> bool {
        self.declarations.is_handle_class()
    }
}

/// Exact declared method members, with an independent check for omitted
/// evidence. This owns no methods, code leases, or presentation targets.
pub(crate) struct SelectedPublicMethodInventory<'a> {
    declarations: &'a runmat_value::SelectedReceiverDeclarations,
    constructor: &'a runmat_value::SelectedReceiverConstructorDisplay,
}

impl SelectedPublicMethodInventory<'_> {
    fn candidates(&self) -> impl Iterator<Item = &runmat_value::SelectedReceiverMethodDeclaration> {
        self.constructor
            .declaration()
            .into_iter()
            .chain(self.declarations.methods().values().map(Arc::as_ref))
    }

    /// Proven public, nonhidden declared rows. Consumers choose their
    /// presentation order; this iterator does not assert a MATLAB order.
    pub(crate) fn declared_public_methods(
        &self,
    ) -> impl Iterator<Item = &runmat_value::SelectedReceiverMethodDeclaration> {
        self.candidates()
            .filter(|method| method_display_admission(method) == MethodDisplayAdmission::Include)
    }

    #[cfg(test)]
    pub(crate) fn needs_more_evidence(&self) -> bool {
        self.declarations.is_handle_class()
            || self.constructor.declaration().is_none()
            || self.candidates().any(|method| {
                method_display_admission(method) == MethodDisplayAdmission::Unqualified
            })
            || self.constructor.declaration().is_some_and(|constructor| {
                method_display_admission(constructor) == MethodDisplayAdmission::Include
                    && self
                        .declarations
                        .method(&constructor.owner.method)
                        .is_some_and(|method| {
                            method_display_admission(method) == MethodDisplayAdmission::Include
                        })
            })
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum MethodDisplayAdmission {
    Include,
    Exclude,
    Unqualified,
}

fn method_display_admission(
    method: &runmat_value::SelectedReceiverMethodDeclaration,
) -> MethodDisplayAdmission {
    use MethodDisplayAdmission::{Exclude, Include, Unqualified};
    if method.access != MemberAccess::Public
        || method.owner.method.is_property_getter()
        || method.owner.method.is_property_setter()
    {
        // Accessors are tied to their property, not directly callable
        // public methods. Their visibility does not qualify a method row.
        return Exclude;
    }
    match method.display.and_then(|display| display.is_hidden) {
        Some(true) => Exclude,
        Some(false) => Include,
        None => Unqualified,
    }
}

pub(crate) fn display_metadata_unavailable(detail: &'static str) -> crate::RuntimeError {
    crate::build_runtime_error(detail)
        .with_identifier("RunMat:ClassDisplayMetadataUnavailable")
        .build()
}

#[derive(Debug)]
pub struct SelectedClassProjection {
    pub(super) classes: HashMap<ClassIdentity, RegisteredRuntimeClass>,
    pub(super) method_bindings: HashMap<(ClassIdentity, MethodName), BoundRuntimeMethod>,
    pub(super) sealed: HashSet<ClassIdentity>,
    pub(super) abstract_classes: HashSet<ClassIdentity>,
    pub(super) enumerations: HashMap<ClassIdentity, Vec<runmat_types::EnumerationDeclaration>>,
    pub(super) generation: ClassRegistryRevision,
    /// One immutable declarative receiver view per constructor class. This
    /// contains only declaration facts and scalar constant literals, never
    /// arbitrary defaults, managed Values, source owners, or body leases.
    receiver_declarations:
        RefCell<HashMap<ClassIdentity, Arc<runmat_value::SelectedReceiverDeclarations>>>,
    // Defaults may contain managed values. The projection can outlive the
    // registry entry it shadows while a constructor is suspended.
    _roots: crate::execution::RootedValueLease,
}

#[derive(Clone, Debug)]
pub struct SelectedReceiverMethodDeclaration {
    pub display: Option<runmat_types::DisplayAttributeFacts>,
    pub owner: ClassMethodOwner,
    pub is_abstract: bool,
    pub access: MemberAccess,
}

impl SelectedClassProjection {
    pub(crate) fn declares_inferior_class(
        &self,
        class: &ClassIdentity,
        other: &ClassIdentity,
    ) -> bool {
        self.classes
            .get(class)
            .is_some_and(|entry| entry.parent.inferior_classes.contains(other))
    }

    /// Derive the canonical receiver declarations once from this already
    /// checked product. Every issued object shares the same Arc, while this
    /// projection alone retains rooted default/static Values.
    pub fn receiver_declarations(
        &self,
        class: &ClassIdentity,
    ) -> Result<Arc<runmat_value::SelectedReceiverDeclarations>, crate::RuntimeError> {
        use runmat_value::SelectedReceiverConstructorDisplay as ConstructorDisplay;

        if let Some(existing) = self.receiver_declarations.borrow().get(class) {
            return Ok(Arc::clone(existing));
        }
        let (ancestry, _) = self.receiver_method_declarations(class)?;
        let is_handle = self.receiver_is_handle_class(class)?;
        let mut classes = HashMap::with_capacity(ancestry.len());
        let mut methods = HashMap::new();
        for name in &ancestry {
            let selected = self.classes.get(name).ok_or_else(|| {
                crate::build_runtime_error("selected receiver declaration is incomplete")
                    .with_identifier("RunMat:ClassProductInvalid")
                    .build()
            })?;
            let mut constructor = ConstructorDisplay::Absent;
            for method in selected.methods.values() {
                let is_constructor = method.role == ClassMethodRole::Constructor;
                if is_constructor && method.is_static {
                    // A host factory can use the constructor role for dispatch.
                    // It is neither a language constructor nor an ordinary
                    // receiver method and does not invalidate this product.
                    continue;
                }
                let owner = ClassMethodOwner {
                    declaring_class: name.clone(),
                    method: method.name.clone(),
                    is_static: method.is_static,
                    role: method.role,
                };
                let standard_substruct = !is_constructor
                    && self
                        .receiver_method_convention(&owner)
                        .is_some_and(|convention| {
                            matches!(
                                convention,
                                super::RuntimeMethodCallingConvention::StandardSubstruct
                            )
                        });
                let declaration = runmat_value::SelectedReceiverMethodDeclaration {
                    display: method.display,
                    owner,
                    is_abstract: method.is_abstract,
                    is_sealed: method.is_sealed,
                    access: method.access.clone(),
                    standard_substruct,
                    host_builtin: (!is_constructor
                        && (name.is_selected_framework_method_base()
                            || runmat_types::standard::hosts_receiver_methods(name)))
                    .then(|| {
                        self.method_bindings
                            .get(&(name.clone(), method.name.clone()))
                    })
                    .flatten()
                    .and_then(|bound| match (&bound.callable, bound.fallback) {
                        (
                            runmat_types::CallableIdentity::Builtin(id),
                            runmat_types::CallableFallbackPolicy::None,
                        ) => Some(id.clone()),
                        _ => None,
                    }),
                };
                if is_constructor {
                    constructor = match constructor {
                        ConstructorDisplay::Absent => ConstructorDisplay::Declared(declaration),
                        _ => ConstructorDisplay::Ambiguous,
                    };
                } else {
                    methods.insert(declaration.owner.clone(), Arc::new(declaration));
                }
            }
            classes.insert(
                name.clone(),
                runmat_value::SelectedReceiverClassDeclaration {
                    inferior_classes: selected.parent.inferior_classes.clone(),
                    display: selected.display,
                    is_sealed: self.sealed.contains(name),
                    constructor,
                    direct_superclasses: selected.parent.names.clone(),
                    properties: selected
                        .properties
                        .iter()
                        .map(|(name, property)| {
                            let constant = if property.is_static
                                && property.is_constant
                                && !property.is_dependent
                                && property.get_access == MemberAccess::Public
                                && property.display.is_some_and(|facts| {
                                    facts.is_hidden == Some(false)
                                        && facts.is_abstract == Some(false)
                                }) {
                                property.default_value.as_ref().and_then(
                                    runmat_value::SelectedReceiverConstant::from_initializer,
                                )
                            } else {
                                None
                            };
                            (
                                name.clone(),
                                runmat_value::SelectedReceiverPropertyDeclaration {
transient_default: if property.display.is_some_and(|d| d.is_transient) { property.default_value.as_ref().and_then(runmat_value::SelectedReceiverConstant::from_initializer) } else { None },
                                    display: property.display,
                                    is_static: property.is_static,
                                    is_constant: property.is_constant,
                                    is_dependent: property.is_dependent,
                                    get_access: property.get_access.clone(),
                                    set_access: property.set_access.clone(),
                                    constant,
                                },
                            )
                        })
                        .collect(),
                    events: selected.events.clone(),
                },
            );
        }
        let declarations = runmat_value::SelectedReceiverDeclarations::new(
            class.clone(),
            is_handle,
            ancestry,
            classes,
            methods,
        )
        .ok_or_else(|| {
            crate::build_runtime_error("selected receiver declarations differ from class product")
                .with_identifier("RunMat:ClassProductInvalid")
                .build()
        })?;
        let declarations = Arc::new(declarations);
        self.receiver_declarations
            .borrow_mut()
            .insert(class.clone(), Arc::clone(&declarations));
        Ok(declarations)
    }
    fn checked_lineage<'a>(
        &'a self,
        class: &'a ClassIdentity,
    ) -> Result<lineage::Lineage<'a>, crate::RuntimeError> {
        let branch = lineage::walk(class, |name| self.classes.get(name));
        if branch.cyclic || branch.missing || branch.repeated_parent {
            return Err(crate::build_runtime_error(
                "selected class ancestry is invalid or incomplete",
            )
            .with_identifier("RunMat:ClassProductInvalid")
            .build());
        }
        Ok(branch)
    }

    pub fn receiver_class_matches(
        &self,
        class: &ClassIdentity,
        ancestry: &[ClassIdentity],
        is_handle_class: bool,
    ) -> bool {
        let Ok(branch) = self.checked_lineage(class) else {
            return false;
        };
        branch
            .ordered
            .iter()
            .any(|name| name.is(runmat_types::standard::HANDLE))
            == is_handle_class
            && branch
                .ordered
                .into_iter()
                .filter(|name| !name.is(runmat_types::standard::HANDLE))
                .eq(ancestry)
    }

    pub fn receiver_event(
        &self,
        class: &ClassIdentity,
        name: &MemberName,
    ) -> Option<(EventDeclaration, ClassIdentity)> {
        self.receiver_member(class, |class| class.events.get(name).cloned())
    }

    pub fn receiver_property(
        &self,
        class: &ClassIdentity,
        name: &MemberName,
    ) -> Option<(RuntimeProperty, ClassIdentity)> {
        self.receiver_member(class, |class| class.properties.get(name).cloned())
    }

    fn receiver_member<T>(
        &self,
        class: &ClassIdentity,
        mut member: impl FnMut(&RegisteredRuntimeClass) -> Option<T>,
    ) -> Option<(T, ClassIdentity)> {
        self.checked_lineage(class)
            .ok()?
            .ordered
            .into_iter()
            .find_map(|owner| {
                if owner.is(runmat_types::standard::HANDLE) {
                    return None;
                }
                Some((member(self.classes.get(owner)?)?, owner.clone()))
            })
    }

    pub fn receiver_declares_method(&self, class: &ClassIdentity, name: &MethodName) -> bool {
        lineage::method(class, name, |name| self.classes.get(name), true)
            .is_ok_and(|method| method.is_some())
    }

    pub fn class_is_or_subclass(&self, class: &ClassIdentity, ancestor: &ClassIdentity) -> bool {
        class == ancestor
            || self
                .checked_lineage(class)
                .is_ok_and(|branch| branch.ordered.contains(&ancestor))
    }

    pub fn receiver_member_accessible(
        self: &std::rc::Rc<Self>,
        owner: &ClassIdentity,
        access: &MemberAccess,
        caller: Option<&ClassIdentity>,
    ) -> bool {
        if access == &MemberAccess::Public {
            return true;
        }
        if crate::context::legacy::active().is_none_or(|runtime| {
            runtime
                .selected_class_projection()
                .is_none_or(|active| !std::rc::Rc::ptr_eq(active, self))
        }) {
            return false;
        }
        match access {
            MemberAccess::Public => true,
            MemberAccess::Private => caller == Some(owner),
            MemberAccess::Immutable => false,
            MemberAccess::Classes(classes) => {
                caller.is_some_and(|class| class == owner || classes.contains(class))
            }
            MemberAccess::Protected => {
                caller.is_some_and(|class| self.class_is_or_subclass(class, owner))
            }
        }
    }

    /// Match the exact declaring class selected by this product.
    pub fn receiver_method_matches(
        &self,
        class: &ClassIdentity,
        ancestry: &[ClassIdentity],
        is_handle_class: bool,
        owner: &ClassMethodOwner,
        access: MemberAccess,
        is_abstract: bool,
        standard_substruct: bool,
    ) -> bool {
        self.receiver_class_matches(class, ancestry, is_handle_class)
            && lineage::method(class, &owner.method, |name| self.classes.get(name), true).is_ok_and(
                |effective| {
                    effective.is_some_and(|(declaring_class, method)| {
                        owner.role == ClassMethodRole::Ordinary
                            && declaring_class == &owner.declaring_class
                            && method.is_static == owner.is_static
                            && method.is_abstract == is_abstract
                            && method.access == access
                            && self
                                .receiver_method_convention(owner)
                                .is_some_and(|convention| {
                                    matches!(
                                        convention,
                                        super::RuntimeMethodCallingConvention::StandardSubstruct
                                    )
                                })
                                == standard_substruct
                    })
                },
            )
    }

    pub fn receiver_is_handle_class(
        &self,
        class: &ClassIdentity,
    ) -> Result<bool, crate::RuntimeError> {
        Ok(self
            .checked_lineage(class)?
            .ordered
            .iter()
            .any(|name| name.is(runmat_types::standard::HANDLE)))
    }

    pub fn receiver_method_convention(
        &self,
        owner: &ClassMethodOwner,
    ) -> Option<super::RuntimeMethodCallingConvention> {
        self.method_bindings
            .get(&(owner.declaring_class.clone(), owner.method.clone()))
            .filter(|bound| bound.declaring_class == owner.declaring_class)
            .map(|bound| bound.convention)
    }

    /// Select effective ordinary methods through the admitted graph only.
    pub fn receiver_method_declarations(
        &self,
        class: &ClassIdentity,
    ) -> Result<
        (
            Vec<ClassIdentity>,
            HashMap<MethodName, SelectedReceiverMethodDeclaration>,
        ),
        crate::RuntimeError,
    > {
        let branch = self.checked_lineage(class)?;
        let mut methods = HashMap::new();
        for owner in branch
            .ordered
            .iter()
            .copied()
            .filter(|name| !name.is(runmat_types::standard::HANDLE))
        {
            for method in self.classes[owner]
                .methods
                .values()
                .filter(|method| method.role == ClassMethodRole::Ordinary)
            {
                if methods.contains_key(&method.name) {
                    continue;
                }
                let (declaring_class, method) = if branch.branching {
                    lineage::method(class, &method.name, |name| self.classes.get(name), true)
                        .ok()
                        .flatten()
                        .ok_or_else(|| {
                            crate::build_runtime_error("selected class method owner is ambiguous")
                                .with_identifier("RunMat:ClassProductInvalid")
                                .build()
                        })?
                } else {
                    (owner, method)
                };
                methods.insert(
                    method.name.clone(),
                    SelectedReceiverMethodDeclaration {
                        display: method.display,
                        owner: ClassMethodOwner {
                            declaring_class: declaring_class.clone(),
                            method: method.name.clone(),
                            is_static: method.is_static,
                            role: ClassMethodRole::Ordinary,
                        },
                        is_abstract: method.is_abstract,
                        access: method.access.clone(),
                    },
                );
            }
        }
        let ancestry = branch
            .ordered
            .into_iter()
            .filter(|name| !name.is(runmat_types::standard::HANDLE))
            .cloned()
            .collect();
        Ok((ancestry, methods))
    }

    pub(super) fn new(
        classes: HashMap<ClassIdentity, RegisteredRuntimeClass>,
        method_bindings: HashMap<(ClassIdentity, MethodName), BoundRuntimeMethod>,
        sealed: HashSet<ClassIdentity>,
        abstract_classes: HashSet<ClassIdentity>,
        enumerations: HashMap<ClassIdentity, Vec<runmat_types::EnumerationDeclaration>>,
        generation: ClassRegistryRevision,
    ) -> Result<Self, crate::RuntimeError> {
        let roots =
            crate::execution::RootedValueLease::for_values(classes.values().flat_map(|class| {
                class
                    .properties
                    .values()
                    .filter_map(|property| property.default_value.as_ref())
            }))
            .map_err(|error| error.into_runtime_error())?;
        Ok(Self {
            classes,
            method_bindings,
            sealed,
            abstract_classes,
            enumerations,
            generation,
            receiver_declarations: RefCell::new(HashMap::new()),
            _roots: roots,
        })
    }
}

#[cfg(test)]
#[path = "selected/tests.rs"]
mod tests;
