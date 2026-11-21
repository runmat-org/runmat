//! Retain a real selected TestCase instance between scheduler phases.

use runmat_types::{ClassIdentity, StaticClassIdentity};
use runmat_value::{BoundFunctionBinding, HandleRef, ObjectInstance, Value};

use crate::context::{RuntimeContext, RuntimeContextLocalId};
use crate::execution::RootedValue;
use crate::RuntimeError;

const TEST_CASE: StaticClassIdentity = runmat_types::standard::UNIT_TEST_CASE;

/// The selected compiler product still owns the constructor and method
/// leases. The runner only retains its admitted instance and may copy it at
/// the boundary from class-level setup to one method attempt.
pub struct SelectedTestClassInstance {
    receiver: RootedValue,
    class: ClassIdentity,
    constructor: BoundFunctionBinding,
    issuer: RuntimeContextLocalId,
}

impl SelectedTestClassInstance {
    /// Accept only the actual result of the intended selected class
    /// constructor. There is no name-only representation of a live case.
    pub fn admit(
        runtime: &RuntimeContext,
        class: ClassIdentity,
        constructor: BoundFunctionBinding,
        receiver: RootedValue,
    ) -> Result<Self, RuntimeError> {
        selected_object(runtime, receiver.value(), &class, &constructor)?;
        Ok(Self {
            receiver,
            class,
            constructor,
            issuer: runtime.local_identity(),
        })
    }

    pub fn receiver(&self) -> &RootedValue {
        &self.receiver
    }

    /// Authenticate the hierarchy used to order fixtures for this instance.
    #[doc(hidden)]
    pub fn fixture_ancestry(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<Vec<ClassIdentity>, RuntimeError> {
        if self.issuer != runtime.local_identity() {
            return Err(case_error(
                "the class-level TestCase belongs to a different session",
            ));
        }
        let (_, object) = selected_object(
            runtime,
            self.receiver.value(),
            &self.class,
            &self.constructor,
        )?;
        let facts = object
            .selected_class()
            .ok_or_else(|| case_error("the TestCase has no selected class hierarchy"))?;
        Ok(facts.ancestry().to_vec())
    }

    /// Snapshot class setup's committed properties in a fresh managed
    /// receiver. Normal property writes subsequently copy on write; handle
    /// properties retain their ordinary reference semantics. Do not execute
    /// the user constructor, getters, setters, or copy methods again.
    pub fn copy_for_method(&self, runtime: &RuntimeContext) -> Result<Self, RuntimeError> {
        if self.issuer != runtime.local_identity() {
            return Err(case_error(
                "the class-level TestCase belongs to a different session",
            ));
        }
        let (original, object) = selected_object(
            runtime,
            self.receiver.value(),
            &self.class,
            &self.constructor,
        )?;
        let root = runmat_gc::gc_allocate_rooted(Value::Object(object)).map_err(|source| {
            crate::runtime_error::semantic_error_with_source(
                "RunMat:Testing:SelectedTestCase",
                "unable to allocate the method-level TestCase",
                source,
            )
        })?;
        let receiver = RootedValue::in_context(
            Value::HandleObject(HandleRef {
                class_name: original.class_name.clone(),
                target: root.handle(),
                valid: true,
            }),
            runtime,
        )?;
        Ok(Self {
            receiver,
            class: self.class.clone(),
            constructor: self.constructor.clone(),
            issuer: self.issuer,
        })
    }
}

fn selected_object<'a>(
    runtime: &RuntimeContext,
    value: &'a Value,
    expected: &ClassIdentity,
    constructor: &BoundFunctionBinding,
) -> Result<(&'a HandleRef, ObjectInstance), RuntimeError> {
    let Value::HandleObject(handle) = value else {
        return Err(case_error(
            "the selected constructor did not return a TestCase handle",
        ));
    };
    if handle.class_name.as_identity() != expected || !crate::is_handle_valid(handle) {
        return Err(case_error("the TestCase receiver is foreign or retired"));
    }
    let Value::Object(object) = runmat_gc::gc_clone_value(&handle.target).map_err(|source| {
        crate::runtime_error::semantic_error_with_source(
            "RunMat:Testing:SelectedTestCase",
            "unable to retain the selected TestCase",
            source,
        )
    })?
    else {
        return Err(case_error("the TestCase handle target is not an object"));
    };
    if object
        .selected_class()
        .is_none_or(|facts| facts.constructor() != constructor)
    {
        return Err(case_error(
            "the TestCase differs from its selected constructor",
        ));
    }
    let view = crate::context::with_original_scope(Some(runtime), || {
        crate::class_registry::checked_receiver_projection(&object)
    })?;
    if view.is_none_or(|view| !view.class_is_or_subclass(expected, &TEST_CASE.owned())) {
        return Err(case_error(
            "the TestCase is missing its selected framework ancestry",
        ));
    }
    Ok((handle, object))
}

fn case_error(message: &'static str) -> RuntimeError {
    crate::runtime_error::semantic_error("RunMat:Testing:SelectedTestCase", message)
}
