//! Invocation-local, exact retained superclass constructor selections.

use runmat_execution::FunctionBindingOrigin;
use runmat_types::{ClassIdentity, ClassMethodOwner, ClassMethodRole, MemberAccess, MethodName};
use runmat_value::BoundFunctionBinding;

/// Invocation-only projection of the selected product's immutable class
/// declaration. VM RegisterClass and Native IR are the two admitted issuers;
/// this is not a mutable registry entry or another source of class identity.
#[derive(Clone, Debug)]
pub struct RetainedClassDeclaration {
    pub class: ClassIdentity,
    pub direct_superclasses: Vec<ClassIdentity>,
    pub constructor: Option<RetainedConstructorDeclaration>,
}

impl RetainedClassDeclaration {
    fn admits_direct_superclass(&self, superclass: &ClassIdentity) -> bool {
        if superclass == &self.class || !self.direct_superclasses.contains(superclass) {
            return false;
        }
        if self.direct_superclasses.len() == 1 {
            return true;
        }
        let mut unique = std::collections::HashSet::new();
        self.direct_superclasses
            .iter()
            .all(|parent| parent != &self.class && unique.insert(parent))
    }
}

#[derive(Clone, Debug)]
pub struct RetainedConstructorDeclaration {
    pub name: MethodName,
    pub is_static: bool,
    pub is_abstract: bool,
    pub access: MemberAccess,
}

#[derive(Clone, Debug)]
pub struct RetainedSuperConstructorBinding {
    pub(crate) requesting_class: ClassIdentity,
    pub(crate) caller_origin: FunctionBindingOrigin,
    pub(crate) target: RetainedSuperConstructorTarget,
}

#[derive(Clone, Debug)]
pub(crate) enum RetainedSuperConstructorTarget {
    Bound {
        origin: FunctionBindingOrigin,
        owner: ClassMethodOwner,
        binding: BoundFunctionBinding,
        access: MemberAccess,
    },
    Implicit {
        parent: ClassIdentity,
    },
}

impl RetainedSuperConstructorTarget {
    pub(super) fn is_admitted_in(&self, runtime: &super::RuntimeContext) -> bool {
        let (origin, owner, binding) = match self {
            Self::Bound {
                origin,
                owner,
                binding,
                ..
            } => (origin, owner, binding),
            Self::Implicit { .. } => return true,
        };
        if owner.role != ClassMethodRole::Constructor || owner.is_static {
            return false;
        }
        match &binding.authority {
            runmat_value::BoundFunctionAuthority::Local { .. } => {
                binding.authority.admits_local(&runtime.session_lease())
                    && binding.authority.local_lease(binding.function).is_some()
                    && binding.authority.export_origin(&runtime.session_lease()) == Some(*origin)
            }
            runmat_value::BoundFunctionAuthority::Portable { origin: issued } => {
                issued == origin
                    && crate::user_functions::resolve_binding_origin_binding_from_runtime(
                        runtime, *origin,
                    )
                    .is_some_and(|issued| issued == *binding)
            }
            runmat_value::BoundFunctionAuthority::SelectedNative { .. } => {
                crate::user_functions::selected_native_binding_admitted(runtime, binding, *origin)
                    && crate::user_functions::resolve_binding_origin_binding_from_runtime(
                        runtime, *origin,
                    )
                    .is_some_and(|issued| issued == *binding)
            }
        }
    }

    pub(crate) fn parent(&self) -> &ClassIdentity {
        match self {
            Self::Bound { owner, .. } => &owner.declaring_class,
            Self::Implicit { parent } => parent,
        }
    }
}

impl RetainedSuperConstructorBinding {
    /// Check the immutable parent/method facts against the exact owner and
    /// leased target. Runtime rechecks session lease and origin at install.
    pub fn from_admitted_definition(
        caller: &RetainedClassDeclaration,
        target: &RetainedClassDeclaration,
        caller_origin: FunctionBindingOrigin,
        target_origin: FunctionBindingOrigin,
        owner: ClassMethodOwner,
        binding: BoundFunctionBinding,
    ) -> Result<Self, crate::RuntimeError> {
        let Some(method) = &target.constructor else {
            return Err(invalid_declaration());
        };
        if !caller.admits_direct_superclass(&target.class)
            || owner.declaring_class != target.class
            || owner.method != method.name
            || owner.role != ClassMethodRole::Constructor
            || owner.is_static
            || method.is_static
            || method.is_abstract
        {
            return Err(invalid_declaration());
        }
        Ok(Self {
            requesting_class: caller.class.clone(),
            caller_origin,
            target: RetainedSuperConstructorTarget::Bound {
                origin: target_origin,
                owner,
                binding,
                access: method.access,
            },
        })
    }

    /// A linked class declaration with no constructor body, or an intrinsic
    /// standard parent, has an exact no-op superclass target. It must not
    /// consult a mutable class registry or later same-named source body.
    pub fn from_admitted_linked_implicit(
        caller: &RetainedClassDeclaration,
        parent: &RetainedClassDeclaration,
        caller_origin: FunctionBindingOrigin,
    ) -> Result<Self, crate::RuntimeError> {
        if !caller.admits_direct_superclass(&parent.class) || parent.constructor.is_some() {
            return Err(invalid_declaration());
        }
        Ok(Self {
            requesting_class: caller.class.clone(),
            caller_origin,
            target: RetainedSuperConstructorTarget::Implicit {
                parent: parent.class.clone(),
            },
        })
    }

    pub fn from_admitted_intrinsic(
        caller: &RetainedClassDeclaration,
        parent: &ClassIdentity,
        caller_origin: FunctionBindingOrigin,
    ) -> Result<Self, crate::RuntimeError> {
        if !caller.admits_direct_superclass(parent)
            || !crate::class_registry::has_intrinsic_implicit_constructor(parent)
        {
            return Err(invalid_declaration());
        }
        Ok(Self {
            requesting_class: caller.class.clone(),
            caller_origin,
            target: RetainedSuperConstructorTarget::Implicit {
                parent: parent.clone(),
            },
        })
    }

    pub(super) fn matches(
        &self,
        caller_origin: FunctionBindingOrigin,
        requesting_class: &ClassIdentity,
        super_class: &ClassIdentity,
    ) -> bool {
        self.caller_origin == caller_origin
            && &self.requesting_class == requesting_class
            && self.target.parent() == super_class
    }
}

fn invalid_declaration() -> crate::RuntimeError {
    crate::build_runtime_error("retained superclass declaration disagrees with its owner")
        .with_identifier("RunMat:ConstructorOwnerInvalid")
        .build()
}

#[cfg(test)]
mod tests;
