//! Executor-neutral member and static-member resolution.
//!
//! This module owns MATLAB struct/object/handle member access, class access
//! control, dependent and dynamic properties, `subsref`/`subsasgn` overloads,
//! graphics-handle compatibility, and canonical GC-barrier stores. Executors
//! provide their current function identity and validated method-frame evidence
//! for access checks, and attach
//! their own frame/source context to returned runtime errors.

use crate::builtins::introspection::dynamicprops;
use crate::call::identity::external_qualified_display_name;
use crate::execution::{RootedValue, RootedValueLease, RootedValueSequence};
use crate::object::dispatch::{
    call_object_property_getter_with_outputs, call_object_property_setter_with_outputs,
};
use crate::object::protocol::ProtocolDispatch;
use crate::RuntimeError;
use runmat_types::ClassIdentity;
use runmat_value::{Closure, Tensor, Value};

const IDENT_PROPERTY_PRIVATE_ACCESS: &str = "RunMat:PropertyPrivateAccess";
const IDENT_PROPERTY_READ_ONLY: &str = "RunMat:PropertyReadOnly";

#[path = "resolve/member_presence.rs"]
mod member_presence;
#[path = "resolve/property_store.rs"]
mod property_store;
pub(crate) use member_presence::{has_stored_member, MemberPresence};

#[path = "resolve/access.rs"]
mod access;
use access::*;
#[path = "resolve/exception.rs"]
mod exception;
pub(crate) use exception::exception_property_value;
pub(crate) use exception::exception_property_value_captured;
#[path = "resolve/graphics.rs"]
mod graphics;
use graphics::*;
#[path = "resolve/read.rs"]
mod read;
#[path = "resolve/read_array.rs"]
mod read_array;
pub use read::{
    load_member, load_member_dynamic, load_member_dynamic_with_context, load_member_with_access,
    load_member_with_context, read_dotted_sequence_with_access, read_dotted_statement_with_access,
    read_member_sequence_text_with_access, read_member_sequence_text_with_context,
    read_member_sequence_with_access, read_member_sequence_with_context,
};
pub(crate) use read::{
    read_default_member_sequence_text_with_optional_access, read_instance_constant,
    read_member_sequence_text_with_optional_access,
};
#[path = "resolve/meta_class.rs"]
mod meta_class;
pub(crate) use meta_class::{meta_class_property, META_CLASS_SCALAR_PROPERTIES};
#[path = "resolve/static.rs"]
mod static_member;
pub(crate) use static_member::{
    declared_enum_member, enumeration_member_name, enumeration_value_in, CLASS_EMPTY_METHOD,
};

/// Project homogeneous numeric objects only after user operator dispatch.
pub fn numeric_array_operand(
    array: &runmat_value::ObjectArray,
) -> Result<Option<Value>, RuntimeError> {
    let scalar = |value: &Value| match value {
        Value::Object(obj) => obj.numeric_base(),
        _ => None,
    };
    // Empty arrays have no element from which to recover the storage type.
    let dtype = if array.is_empty() {
        let Some(base) = runmat_types::standard::NUMERIC_AND_LOGICAL_CLASSES
            .into_iter()
            .find(|base| {
                crate::class_registry::is_class_or_subclass(array.class_name(), &base.owned())
            })
        else {
            return Ok(None);
        };
        match runmat_types::IntegerClass::from_class_name(base.display_name()) {
            Some(class) => class.into(),
            None if base == runmat_types::standard::SINGLE => runmat_value::NumericDType::F32,
            None => runmat_value::NumericDType::F64,
        }
    } else if let Some(first) = array.data().first().and_then(scalar) {
        first.numeric_dtype()
    } else {
        return Ok(None);
    };
    let mut storage = runmat_value::NumericStorage::zeros(dtype, array.len());
    for (index, item) in array.data().iter().enumerate() {
        let Some(value) = scalar(item) else {
            return Ok(None);
        };
        storage
            .set_value(index, value)
            .map_err(|message| mex("RunMat:NumericBase", &message))?;
    }
    runmat_value::Tensor::from_numeric_storage(storage, array.shape().to_vec())
        .map(|tensor| Some(Value::Tensor(tensor)))
        .map_err(|message| mex("RunMat:NumericBase", &message))
}

pub(crate) fn numeric_enumeration_operand(value: Value) -> Result<Value, RuntimeError> {
    Ok(match &value {
        Value::ObjectArray(array) => numeric_array_operand(array)?.unwrap_or(value),
        Value::Object(object) => enumeration_member_name(object)
            .and_then(|member| {
                crate::class_registry::enumeration_number(object.class_name(), member)
            })
            .map(Value::Num)
            .or_else(|| {
                object.numeric_base().map(|x| match x.into_int_value() {
                    Some(n) => Value::Int(n),
                    None => Value::Num(x.materialize_f64()),
                })
            })
            .unwrap_or(value),
        _ => value,
    })
}

pub use static_member::{load_static_member, lookup_enumeration_value};
#[path = "resolve/member_scope.rs"]
mod member_scope;
#[path = "resolve/store.rs"]
mod store;
pub(crate) use member_scope::{ContextualMemberScope, MemberStoreScope, OrdinaryMemberScope};
use store::store_member_with_context;
pub use store::{
    store_member, store_member_dynamic, store_member_in_context, store_member_traced_with_access,
    write_back_member_with_access,
};
pub(crate) use store::{
    store_member_text_with_optional_access_scope, write_back_member_text_with_optional_access,
};
#[path = "resolve/store_sequence.rs"]
mod store_sequence;
pub use store_sequence::{
    member_sequence_cardinality, store_member_dynamic_traced,
    store_member_dynamic_traced_in_context, store_member_sequence_traced,
    store_member_sequence_traced_in_context, store_member_sequence_traced_with_access,
    store_member_sequence_values, store_member_sequence_values_in_context, store_member_traced,
    store_member_traced_in_context,
};
pub(crate) use store_sequence::{
    store_default_member_sequence_values, store_member_sequence_values_with_optional_access_scope,
};
#[cfg(test)]
#[path = "resolve/tests.rs"]
mod tests;
