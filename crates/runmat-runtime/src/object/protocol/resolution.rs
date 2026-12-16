use super::{ObjectAccessContext, ObjectProtocol};
use crate::call::closures::method_access_permitted_for_class;
use crate::runtime_error::semantic_error;
use crate::RuntimeError;
use runmat_types::{
    CallableFallbackPolicy, CallableIdentity, ClassIdentity, MemberAccess, MethodName,
};
use runmat_value::Value;
use runmat_value::{
    SelectedObjectClassFacts, SelectedObjectMethod, SelectedReceiverMethodDeclaration,
};
use std::{rc::Rc, sync::Arc};

mod intra_class;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectProtocolCallingConvention {
    StandardSubstruct,
    IndexingOperations,
    DirectArguments,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedObjectMethod {
    pub registry_generation: Option<crate::class_registry::ClassRegistryRevision>,
    pub class: ClassIdentity,
    pub declaring_class: ClassIdentity,
    pub method: MethodName,
    pub target: ResolvedObjectMethodTarget,
    pub fallback: CallableFallbackPolicy,
    pub convention: ObjectProtocolCallingConvention,
    pub access: MemberAccess,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolvedObjectMethodTarget {
    Named(CallableIdentity),
    /// Registered linked body selected by its exact portable/local issuance,
    /// not by the method's textual declaration name.
    RegisteredBound(runmat_value::BoundFunctionBinding),
    /// Receiver storage is not issuance authority. The selected VM invoker
    /// checks this owner and lease against the actual body before execution.
    Selected(
        Rc<SelectedObjectClassFacts>,
        runmat_types::ClassMethodOwner,
        runmat_value::BoundFunctionBinding,
    ),
    SelectedHost(Rc<SelectedObjectClassFacts>, runmat_types::BuiltinId),
}

/// A use of the receiver's immutable declaration, without constructing a
/// second owned class identity, name or dispatch route list.
pub(crate) struct RetainedObjectMethod<'a> {
    pub(super) receiver: &'a Value,
    pub(super) facts: Rc<SelectedObjectClassFacts>,
    pub(super) declaration: Arc<SelectedReceiverMethodDeclaration>,
}

pub(crate) enum RetainedInstanceSelection<'a> {
    Unselected,
    Absent,
    Selected(RetainedObjectMethod<'a>),
}

pub(crate) fn select_retained_instance_method<'a>(
    runtime: &crate::context::RuntimeContext,
    value: &'a Value,
    name: &str,
) -> Result<RetainedInstanceSelection<'a>, RuntimeError> {
    let _entry = runtime.enter();
    let Some(facts) = selected_receiver_facts(value)? else {
        return Ok(RetainedInstanceSelection::Unselected);
    };
    let projection = crate::class_registry::checked_receiver_facts(&facts)?;
    let method = crate::dispatcher::with_selected_class_access(runtime, |caller| {
        resolve_receiver_method(
            &facts,
            &projection,
            name,
            caller,
            DeclaredMethodKind::Instance,
        )
    })?;
    let Some(method) = method else {
        return Ok(RetainedInstanceSelection::Absent);
    };
    if method.binding.is_none() || method.host_builtin.is_some() {
        return Err(missing_selected_body());
    }
    let declaration = Arc::clone(&method.declaration);
    Ok(RetainedInstanceSelection::Selected(RetainedObjectMethod {
        receiver: value,
        facts,
        declaration,
    }))
}

/// A resolved object override, or default indexing when no override applies.
/// The method stays inline; protocol resolution adds no heap allocation.
pub type ProtocolResolution = Option<ResolvedObjectMethod>;

pub fn resolved_method_is_current(method: &ResolvedObjectMethod) -> bool {
    if matches!(
        method.target,
        ResolvedObjectMethodTarget::Selected(..) | ResolvedObjectMethodTarget::SelectedHost(..)
    ) {
        return true;
    }
    if method.registry_generation.is_none() && method.class.is(runmat_types::standard::MEXCEPTION) {
        return intrinsic_exception_method(&method.method).as_ref() == Some(method);
    }
    crate::class_registry::lookup_bound_method(&method.class, &method.method).is_some_and(|bound| {
        Some(bound.registry_generation) == method.registry_generation
            && bound.declaring_class == method.declaring_class
            && method.target
                == bound
                    .bound_function
                    .map(ResolvedObjectMethodTarget::RegisteredBound)
                    .unwrap_or(ResolvedObjectMethodTarget::Named(bound.callable))
            && bound.convention
                == match method.convention {
                    ObjectProtocolCallingConvention::StandardSubstruct => {
                        crate::class_registry::RuntimeMethodCallingConvention::StandardSubstruct
                    }
                    ObjectProtocolCallingConvention::IndexingOperations => return false,
                    ObjectProtocolCallingConvention::DirectArguments => {
                        crate::class_registry::RuntimeMethodCallingConvention::Direct
                    }
                }
    })
}

pub(crate) fn selected_receiver_facts(
    base: &Value,
) -> Result<Option<Rc<SelectedObjectClassFacts>>, RuntimeError> {
    match base {
        Value::Object(object) => {
            if object.selected_class().is_some_and(|facts| {
                !crate::class_registry::compatible_payload(object, facts.declarations())
            }) {
                return Err(semantic_error(
                    "SelectedObjectReceiverInvalid",
                    "selected receiver also carries native object authority",
                ));
            }
            if object
                .selected_class()
                .is_some_and(|facts| facts.is_handle_class())
            {
                return Err(semantic_error(
                    "SelectedObjectReceiverInvalid",
                    "selected handle class is not a handle receiver",
                ));
            }
            Ok(object.selected_class().cloned())
        }
        Value::HandleObject(handle) if handle.valid => {
            runmat_gc::gc_with_value(&handle.target, |target| match target {
                Value::Object(object) if object.class_name() == &handle.class_name => {
                    if object.selected_class().is_some() && object.has_native_payload() {
                        return Err(semantic_error(
                            "SelectedObjectReceiverInvalid",
                            "selected handle target also carries native object authority",
                        ));
                    }
                    if object
                        .selected_class()
                        .is_some_and(|facts| !facts.is_handle_class())
                    {
                        return Err(semantic_error(
                            "SelectedObjectReceiverInvalid",
                            "selected value class is not a handle receiver",
                        ));
                    }
                    Ok(object.selected_class().cloned())
                }
                _ => Err(semantic_error(
                    "SelectedObjectReceiverInvalid",
                    "selected handle target is not its class object",
                )),
            })
            .map_err(|_| {
                semantic_error(
                    "SelectedObjectReceiverInvalid",
                    "selected handle target is unavailable",
                )
            })?
        }
        Value::HandleObject(_) => Err(semantic_error(
            "SelectedObjectReceiverInvalid",
            "object handle is invalid",
        )),
        Value::ObjectArray(array) if array.has_subclass_elements() => Ok(None),
        Value::ObjectArray(array) => {
            if array.data().is_empty() {
                return match (
                    array.selected_provenance(),
                    array.has_unselected_provenance(),
                ) {
                    ([], _) => Ok(None),
                    ([facts], false) => Ok(Some(Rc::clone(facts))),
                    _ => Err(semantic_error(
                        "SelectedObjectReceiverInvalid",
                        "empty object array has ambiguous retained class products",
                    )),
                };
            }
            let mut selected: Option<Option<Rc<SelectedObjectClassFacts>>> = None;
            for element in array.data() {
                let facts = selected_receiver_facts(element)?;
                match (&selected, facts) {
                    (None, facts) => selected = Some(facts),
                    // Each constructor call may publish its own copy of the
                    // class product's facts; equal facts name the same product.
                    (Some(Some(previous)), Some(facts))
                        if Rc::ptr_eq(previous, &facts) || **previous == *facts => {}
                    (Some(None), None) => {}
                    // A Layer array may hold built-in layers and custom
                    // layers (classes derived from nnet.layer.Layer); its
                    // receiver is the built-in Layer family.
                    _ if array.class_name().is(runmat_types::standard::LAYER_CLASS) => {
                        return Ok(None)
                    }
                    _ => {
                        return Err(semantic_error(
                            "SelectedObjectReceiverInvalid",
                            "object array mixes distinct selected class products",
                        ))
                    }
                }
            }
            Ok(selected.flatten())
        }
        _ => Ok(None),
    }
}

/// An issued receiver's absent method cannot be filled by a later ambient
/// same-named class publication. Stored properties remain a separate route.
pub fn selected_receiver_has_authority(base: &Value) -> Result<bool, RuntimeError> {
    Ok(is_deferred_tall_receiver(base)
        || matches!(base,Value::ObjectArray(a) if a.has_subclass_elements())
        || selected_receiver_facts(base)?.is_some())
}

pub(crate) fn is_deferred_tall_receiver(value: &Value) -> bool {
    match value {
        Value::Object(object) => object.deferred_tall().is_some(),
        Value::ObjectArray(array) if array.class_name().is(runmat_types::standard::TALL) => {
            array.data().iter().any(is_deferred_tall_receiver)
        }
        _ => false,
    }
}

pub(crate) fn deferred_tall_member_error() -> RuntimeError {
    semantic_error(
        "RunMat:tall:UnsupportedOperation",
        "gather a tall value before accessing its members or indices",
    )
}

fn selected_method(
    facts: &Rc<SelectedObjectClassFacts>,
    method_name: &MethodName,
    access: &ObjectAccessContext,
) -> Result<Option<ResolvedObjectMethod>, RuntimeError> {
    selected_method_kind(facts, method_name, access, DeclaredMethodKind::Instance)
}

#[derive(Clone, Copy)]
enum DeclaredMethodKind {
    Dotted,
    Instance,
    Static,
}

impl DeclaredMethodKind {
    fn validate(self, is_static: bool, name: &str) -> Result<(), RuntimeError> {
        match (self, is_static) {
            (Self::Dotted, _) | (Self::Instance, false) | (Self::Static, true) => Ok(()),
            (Self::Instance, true) => Err(semantic_error(
                "MethodStaticOnInstance",
                format!("Method '{name}' is static"),
            )),
            (Self::Static, false) => Err(semantic_error(
                "MethodInstanceOnClass",
                format!("Method '{name}' is not static"),
            )),
        }
    }
}

fn selected_method_kind(
    facts: &Rc<SelectedObjectClassFacts>,
    method_name: &MethodName,
    access: &ObjectAccessContext,
    kind: DeclaredMethodKind,
) -> Result<Option<ResolvedObjectMethod>, RuntimeError> {
    if facts.method(method_name).is_none() {
        return Ok(None);
    }
    let projection = crate::class_registry::checked_receiver_facts(facts)?;
    let Some(method) = resolve_receiver_method(
        facts,
        &projection,
        method_name.display_name(),
        access.caller_class.as_ref(),
        kind,
    )?
    else {
        return Ok(None);
    };
    resolved_selected_method(facts, method, method_name)
}

/// An instance method of a selected receiver, called by a framework
/// base-class method running on that receiver (for example the subset
/// method a custom datastore inherits from matlab.io.datastore.Subsettable,
/// which calls the subclass's protected subsetByReadIndices). The base class
/// declares the method, so the call has protected access to the receiver's
/// own implementation; private methods stay private to their class.
pub(crate) fn resolve_receiver_scope_method(
    base: &Value,
    method_name: &MethodName,
) -> Result<Option<ResolvedObjectMethod>, RuntimeError> {
    let Some(facts) = selected_receiver_facts(base)? else {
        return Ok(None);
    };
    let projection = crate::class_registry::checked_receiver_facts(&facts)?;
    let name = method_name.display_name();
    let Some(method) = facts.method_named(name) else {
        return Ok(None);
    };
    DeclaredMethodKind::Instance.validate(method.owner.is_static, name)?;
    if method.is_abstract {
        return Err(semantic_error(
            "MethodAbstract",
            format!("Method '{name}' is abstract"),
        ));
    }
    let permitted = match method.access {
        runmat_types::MemberAccess::Public => true,
        runmat_types::MemberAccess::Immutable => false,
        runmat_types::MemberAccess::Classes(ref classes) => classes.contains(facts.class()),
        runmat_types::MemberAccess::Protected => {
            projection.class_is_or_subclass(facts.class(), &method.owner.declaring_class)
        }
        runmat_types::MemberAccess::Private => false,
    };
    if !permitted {
        return Err(semantic_error(
            "MethodPrivate",
            format!("Method '{name}' is private"),
        ));
    }
    resolved_selected_method(&facts, method, method_name)
}

fn resolved_selected_method(
    facts: &Rc<SelectedObjectClassFacts>,
    method: &SelectedObjectMethod,
    method_name: &MethodName,
) -> Result<Option<ResolvedObjectMethod>, RuntimeError> {
    let target = if let Some(builtin) = method.host_builtin.as_ref() {
        ResolvedObjectMethodTarget::SelectedHost(Rc::clone(facts), builtin.clone())
    } else {
        let binding = method
            .binding
            .as_ref()
            .cloned()
            .ok_or_else(missing_selected_body)?;
        ResolvedObjectMethodTarget::Selected(Rc::clone(facts), method.owner.clone(), binding)
    };
    Ok(Some(ResolvedObjectMethod {
        registry_generation: None,
        class: facts.class().clone(),
        declaring_class: method.owner.declaring_class.clone(),
        method: method_name.clone(),
        target,
        fallback: CallableFallbackPolicy::None,
        convention: if method.standard_substruct {
            ObjectProtocolCallingConvention::StandardSubstruct
        } else {
            ObjectProtocolCallingConvention::DirectArguments
        },
        access: method.access.clone(),
    }))
}

fn resolve_receiver_method<'a>(
    facts: &'a SelectedObjectClassFacts,
    projection: &crate::class_registry::SelectedReceiverView,
    name: &str,
    caller_class: Option<&ClassIdentity>,
    kind: DeclaredMethodKind,
) -> Result<Option<&'a SelectedObjectMethod>, RuntimeError> {
    let Some(method) = facts.method_named(name) else {
        return Ok(None);
    };
    kind.validate(method.owner.is_static, name)?;
    if method.is_abstract {
        return Err(semantic_error(
            "MethodAbstract",
            format!("Method '{name}' is abstract"),
        ));
    }
    if !projection.receiver_member_accessible(
        &method.owner.declaring_class,
        &method.access,
        caller_class,
    ) {
        let (identifier, visibility) = match method.access {
            MemberAccess::Immutable => ("MethodPrivate", "immutable"),
            MemberAccess::Classes(_) => ("MethodPrivate", "restricted"),
            MemberAccess::Protected => ("MethodProtected", "protected"),
            _ => ("MethodPrivate", "private"),
        };
        return Err(semantic_error(
            identifier,
            format!("Method '{name}' is {visibility}"),
        ));
    }
    Ok(Some(method))
}

fn missing_selected_body() -> RuntimeError {
    semantic_error(
        "SelectedObjectMethodMissing",
        "selected class method has no admitted body",
    )
}

#[derive(Clone, Copy)]
pub(crate) enum IndexHook {
    Reference,
    Assign { delete: bool },
    ListLength,
}

/// The first selector chooses the mixin. Inside the class, use ordinary
/// property access so the hook can read and update the backing data.
pub(crate) fn resolve_index_hook(
    base: &Value,
    steps: &[crate::object::indexing::ObjectSubscript],
    hook: IndexHook,
    access: &ObjectAccessContext,
) -> Result<ProtocolResolution, RuntimeError> {
    let Some(first) = steps.first() else {
        return Ok(None);
    };
    selected_index_hook(base, first.kind(), hook, access)
}

pub fn resolve_parenthesis_protocol(
    base: &Value,
    op: crate::object::indexing::ObjectIndexOp,
    delete: bool,
) -> Result<ProtocolResolution, RuntimeError> {
    resolve_selector_protocol(
        base,
        crate::object::indexing::ObjectIndexKind::Paren,
        op,
        delete,
    )
}

pub fn resolve_brace_protocol(
    base: &Value,
    op: crate::object::indexing::ObjectIndexOp,
) -> Result<ProtocolResolution, RuntimeError> {
    resolve_selector_protocol(
        base,
        crate::object::indexing::ObjectIndexKind::Brace,
        op,
        false,
    )
}

fn resolve_selector_protocol(
    base: &Value,
    kind: crate::object::indexing::ObjectIndexKind,
    op: crate::object::indexing::ObjectIndexOp,
    delete: bool,
) -> Result<ProtocolResolution, RuntimeError> {
    use crate::object::indexing::ObjectIndexOp;
    let access = ObjectAccessContext::from_legacy_function_name(None);
    let hook = match op {
        ObjectIndexOp::Subsref => IndexHook::Reference,
        ObjectIndexOp::Subsasgn => IndexHook::Assign { delete },
    };
    if let Some(method) = selected_index_hook(base, kind, hook, &access)? {
        return Ok(Some(method));
    }
    crate::object::dispatch::resolve_object_index_protocol_with_access(
        base,
        op,
        None,
        Some(&access),
    )
}

impl super::ProtocolDispatch {
    pub(crate) fn resolve_member(
        self,
        base: &Value,
        protocol: ObjectProtocol,
        access: &ObjectAccessContext,
    ) -> Result<ProtocolResolution, RuntimeError> {
        if matches!(self, Self::Resolve) {
            let hook = match protocol {
                ObjectProtocol::Subsref => IndexHook::Reference,
                ObjectProtocol::Subsasgn => IndexHook::Assign { delete: false },
                _ => return self.resolve(base, protocol, access),
            };
            if let Some(method) = selected_index_hook(
                base,
                crate::object::indexing::ObjectIndexKind::Member,
                hook,
                access,
            )? {
                return Ok(Some(method));
            }
        }
        self.resolve(base, protocol, access)
    }
}

fn selected_index_hook(
    base: &Value,
    kind: crate::object::indexing::ObjectIndexKind,
    hook: IndexHook,
    access: &ObjectAccessContext,
) -> Result<ProtocolResolution, RuntimeError> {
    use crate::object::indexing::ObjectIndexKind;
    use runmat_types::standard;
    let Some(facts) = selected_receiver_facts(base)? else {
        return Ok(None);
    };
    let (parent, reference, assign, length) = match kind {
        ObjectIndexKind::Paren => (
            standard::MIXIN_REDEFINES_PAREN,
            "parenReference",
            "parenAssign",
            "parenListLength",
        ),
        ObjectIndexKind::Brace => (
            standard::MIXIN_REDEFINES_BRACE,
            "braceReference",
            "braceAssign",
            "braceListLength",
        ),
        ObjectIndexKind::Member => (
            standard::MIXIN_REDEFINES_DOT,
            "dotReference",
            "dotAssign",
            "dotListLength",
        ),
    };
    if !crate::class_registry::checked_receiver_facts(&facts)?
        .class_is_or_subclass(facts.class(), &parent.owned())
    {
        return Ok(None);
    }
    let (protocol, name) = match hook {
        IndexHook::Reference => (ObjectProtocol::Subsref, reference),
        IndexHook::ListLength => (ObjectProtocol::Subsref, length),
        IndexHook::Assign { delete: true } if kind == ObjectIndexKind::Paren => {
            (ObjectProtocol::Subsasgn, "parenDelete")
        }
        IndexHook::Assign { .. } => (ObjectProtocol::Subsasgn, assign),
    };
    if intra_class::uses_builtin_indexing(facts.class(), protocol, access, Some(&facts))? {
        return Ok(None);
    }
    let mut method = resolve_receiver_scope_method(base, &MethodName::from(name))?
        .ok_or_else(missing_selected_body)?;
    method.convention = ObjectProtocolCallingConvention::IndexingOperations;
    Ok(Some(method))
}

pub fn resolve_object_protocol(
    base: &Value,
    protocol: ObjectProtocol,
    access: &ObjectAccessContext,
) -> Result<ProtocolResolution, RuntimeError> {
    if is_deferred_tall_receiver(base) {
        return Err(deferred_tall_member_error());
    }
    // The issued half intrinsic owns its numeric geometry. A same-named
    // loaded class does not acquire its indexing or end protocol.
    if crate::indexing::object::half::payload(base).is_some() {
        return Ok(None);
    }
    if crate::class_registry::validate_bootstrapped_value_receiver(None, base)?
        == Some(runmat_value::BootstrappedValueClass::MatlabRelease)
    {
        return Ok(None);
    }
    let Some(class) = crate::object::indexing::class_name_from_base(base).cloned() else {
        return Ok(None);
    };
    let method_name = protocol.method();
    if let Value::ObjectArray(array) = base {
        if array.has_subclass_elements() {
            return shared_array_method(array, &method_name, access, DeclaredMethodKind::Instance);
        }
    }
    let selected = selected_receiver_facts(base)?;
    if intra_class::uses_builtin_indexing(&class, protocol, access, selected.as_deref())? {
        return Ok(None);
    }
    if let Some(facts) = selected {
        let Some(method) = selected_method(&facts, &method_name, access)? else {
            return Ok(None);
        };
        if access.active_protocol == Some(protocol)
            && access.selected_active_owner.as_ref().is_some_and(|active| {
                matches!(&method.target, ResolvedObjectMethodTarget::Selected(_, owner, _) if active == owner)
            })
        {
            return Ok(None);
        }
        if protocol.uses_standard_substruct()
            && method.convention != ObjectProtocolCallingConvention::StandardSubstruct
        {
            return Err(semantic_error(
                "InvalidObjectProtocolBinding",
                "selected object protocol has an invalid calling convention",
            ));
        }
        return Ok(Some(method));
    }
    if let Some(bound) = crate::class_registry::lookup_bound_method(&class, &method_name) {
        if access.active_protocol == Some(protocol) {
            if let Some(active) = access.active_method.as_ref().filter(|active| {
                active.declaring_class == bound.declaring_class
                    && active.method == bound.declaration.name
            }) {
                if active.registry_generation != bound.registry_generation
                    || active.callable != bound.callable
                {
                    return Err(semantic_error(
                        "StaleObjectMethodFrame",
                        "the active object protocol binding changed; rebuild or reload the class",
                    ));
                }
                return Ok(None);
            }
        }
        let method = &bound.declaration;
        if method.is_static {
            return Err(semantic_error(
                "MethodStaticOnInstance",
                format!("Method '{}' is static", method_name.0),
            ));
        }
        if method.is_abstract {
            return Err(semantic_error(
                "MethodAbstract",
                format!("Method '{}' is abstract", method_name.0),
            ));
        }
        if !method_access_permitted_for_class(
            &bound.declaring_class,
            &method.access,
            access.caller_class.as_ref(),
        ) {
            let (identifier, visibility) = match method.access {
                MemberAccess::Immutable => ("MethodPrivate", "immutable"),
                MemberAccess::Classes(_) => ("MethodPrivate", "restricted"),
                MemberAccess::Protected => ("MethodProtected", "protected"),
                _ => ("MethodPrivate", "private"),
            };
            return Err(semantic_error(
                identifier,
                format!("Method '{}' is {visibility}", method_name.0),
            ));
        }
        let convention = match bound.convention {
            crate::class_registry::RuntimeMethodCallingConvention::StandardSubstruct => {
                ObjectProtocolCallingConvention::StandardSubstruct
            }
            crate::class_registry::RuntimeMethodCallingConvention::Direct
                if !protocol.uses_standard_substruct() =>
            {
                ObjectProtocolCallingConvention::DirectArguments
            }
            crate::class_registry::RuntimeMethodCallingConvention::Direct => {
                return Err(semantic_error(
                    "InvalidObjectProtocolBinding",
                    format!(
                        "Method '{}' has an invalid object protocol binding",
                        method_name.0
                    ),
                ));
            }
        };
        return Ok(Some(ResolvedObjectMethod {
            registry_generation: Some(bound.registry_generation),
            class,
            declaring_class: bound.declaring_class,
            method: method_name,
            target: bound
                .bound_function
                .map(ResolvedObjectMethodTarget::RegisteredBound)
                .unwrap_or(ResolvedObjectMethodTarget::Named(bound.callable)),
            fallback: bound.fallback,
            convention,
            access: method.access.clone(),
        }));
    }

    Ok(None)
}

/// Resolve an ordinary declared instance method to the same immutable typed
/// binding used by protocol dispatch. Absence is distinct from an invalid,
/// inaccessible, static, or abstract declaration.
pub fn resolve_declared_object_method(
    base: &Value,
    method_name: &MethodName,
    access: &ObjectAccessContext,
) -> Result<Option<ResolvedObjectMethod>, RuntimeError> {
    resolve_declared_object_method_kind(base, method_name, access, DeclaredMethodKind::Instance)
        .map(|resolved| resolved.map(|(method, _)| method))
}

/// Resolve a static factory using its prototype's retained class product.
/// A same-named current class cannot replace an absent retained method.
pub(crate) fn resolve_declared_object_static_method(
    base: &Value,
    method_name: &MethodName,
    access: &ObjectAccessContext,
) -> Result<Option<ResolvedObjectMethod>, RuntimeError> {
    resolve_declared_object_method_kind(base, method_name, access, DeclaredMethodKind::Static)
        .map(|resolved| resolved.map(|(method, _)| method))
}

/// Dotted dispatch accepts both method roles. Only instance calls receive the base.
pub(crate) fn resolve_dotted_method(
    base: &Value,
    method_name: &MethodName,
    access: &ObjectAccessContext,
) -> Result<Option<(ResolvedObjectMethod, bool)>, RuntimeError> {
    resolve_declared_object_method_kind(base, method_name, access, DeclaredMethodKind::Dotted)
}

/// Array calls are limited to sealed methods with the same declaration
/// and issued body on every element. Scalar indexing retains the leaf.
fn shared_array_method(
    array: &runmat_value::ObjectArray,
    name: &MethodName,
    access: &ObjectAccessContext,
    kind: DeclaredMethodKind,
) -> Result<ProtocolResolution, RuntimeError> {
    let mut selected: Option<Rc<SelectedObjectClassFacts>> = None;
    for element in array.data() {
        let Some(facts) = selected_receiver_facts(element)? else {
            return Ok(None);
        };
        let view = crate::class_registry::checked_receiver_facts(&facts)?;
        let Some(entry) = facts.method(name) else {
            return Ok(None);
        };
        if entry.owner.is_static
            || !entry.is_sealed
            || !view.class_is_or_subclass(array.class_name(), &entry.owner.declaring_class)
        {
            return Ok(None);
        }
        if let Some(previous) = &selected {
            let same_body = previous.method(name).is_some_and(|prior| {
                if prior == entry {
                    return true;
                }
                // Sibling constructors may retain different dependency graphs.
                // Require the same sealed declaration and a live issuer with
                // the same definition lease or exact immutable export origin.
                if prior.declaration != entry.declaration {
                    return false;
                }
                let (Some(left), Some(right)) = (&prior.binding, &entry.binding) else {
                    return false;
                };
                use runmat_value::BoundFunctionAuthority::Local;
                let (
                    Local {
                        issuer: a,
                        definition: first,
                        ..
                    },
                    Local {
                        issuer: b,
                        definition: second,
                        ..
                    },
                ) = (&left.authority, &right.authority)
                else {
                    return false;
                };
                a.ptr_eq(b)
                    && a.strong_count() > 0
                    && (first == second
                        || left
                            .authority
                            .export_origin(a)
                            .is_some_and(|origin| right.authority.export_origin(b) == Some(origin)))
            });
            if !same_body {
                return Err(semantic_error(
                    "SelectedObjectReceiverInvalid",
                    "array elements disagree on the shared method definition",
                ));
            }
        } else {
            selected = Some(facts)
        }
    }
    match selected {
        Some(facts) => selected_method_kind(&facts, name, access, kind),
        None => Ok(None),
    }
}

fn resolve_declared_object_method_kind(
    base: &Value,
    method_name: &MethodName,
    access: &ObjectAccessContext,
    kind: DeclaredMethodKind,
) -> Result<Option<(ResolvedObjectMethod, bool)>, RuntimeError> {
    if matches!(base, Value::MException(_)) {
        let method = intrinsic_exception_method(method_name);
        if method.is_some() {
            kind.validate(false, method_name.display_name())?;
        }
        return Ok(method.map(|method| (method, false)));
    }
    if is_deferred_tall_receiver(base) || crate::indexing::object::half::payload(base).is_some() {
        return Ok(None);
    }
    let Some(class) = crate::object::indexing::class_name_from_base(base).cloned() else {
        return Ok(None);
    };
    if let Value::ObjectArray(array) = base {
        if array.has_subclass_elements() {
            return shared_array_method(array, method_name, access, kind)
                .map(|result| result.map(|method| (method, false)));
        }
    }
    if let Some(facts) = selected_receiver_facts(base)? {
        let is_static = facts
            .method(method_name)
            .is_some_and(|method| method.owner.is_static);
        return selected_method_kind(&facts, method_name, access, kind)
            .map(|resolved| resolved.map(|method| (method, is_static)));
    }
    let Some(bound) = crate::class_registry::lookup_bound_method(&class, method_name) else {
        return Ok(None);
    };
    let method = &bound.declaration;
    kind.validate(method.is_static, method_name.display_name())?;
    if method.is_abstract {
        return Err(semantic_error(
            "MethodAbstract",
            format!("Method '{}' is abstract", method_name.0),
        ));
    }
    if !method_access_permitted_for_class(
        &bound.declaring_class,
        &method.access,
        access.caller_class.as_ref(),
    ) {
        let (identifier, visibility) = match method.access {
            MemberAccess::Immutable => ("MethodPrivate", "immutable"),
            MemberAccess::Classes(_) => ("MethodPrivate", "restricted"),
            MemberAccess::Protected => ("MethodProtected", "protected"),
            _ => ("MethodPrivate", "private"),
        };
        return Err(semantic_error(
            identifier,
            format!("Method '{}' is {visibility}", method_name.0),
        ));
    }
    Ok(Some((
        ResolvedObjectMethod {
            registry_generation: Some(bound.registry_generation),
            class,
            declaring_class: bound.declaring_class,
            method: method_name.clone(),
            target: bound
                .bound_function
                .map(ResolvedObjectMethodTarget::RegisteredBound)
                .unwrap_or(ResolvedObjectMethodTarget::Named(bound.callable)),
            fallback: bound.fallback,
            convention: ObjectProtocolCallingConvention::DirectArguments,
            access: method.access.clone(),
        },
        method.is_static,
    )))
}

/// An actual exception Value has an intrinsic, sealed class. Resolve it from
/// the immutable standard declaration rather than a mutable class of the same
/// name, then use the normal resolved-method invocation and output validation.
fn intrinsic_exception_method(method: &MethodName) -> Option<ResolvedObjectMethod> {
    let class = runmat_types::standard::MEXCEPTION.owned();
    let declaration = runmat_builtins::standard_class_declaration(&class)?;
    let entry = declaration.methods.into_iter().find(|entry| {
        entry.name == *method
            && !entry.is_static
            && !entry.attributes.is_abstract
            && entry.attributes.access == MemberAccess::Public
    })?;
    let CallableIdentity::Builtin(_) = &entry.callable else {
        return None;
    };
    Some(ResolvedObjectMethod {
        registry_generation: None,
        class: class.clone(),
        declaring_class: class,
        method: entry.name,
        target: ResolvedObjectMethodTarget::Named(entry.callable),
        fallback: CallableFallbackPolicy::None,
        convention: ObjectProtocolCallingConvention::DirectArguments,
        access: entry.attributes.access.clone(),
    })
}

#[cfg(test)]
#[path = "resolution/tests.rs"]
mod tests;
