//! Typed TCP receiver admission. Public object properties never grant socket
//! access; only the sealed native payload can be presented to the service.

use runmat_types::StaticClassIdentity;
use runmat_value::{ForeignRef, Value};

pub(super) fn authority(value: &Value, class: StaticClassIdentity) -> Option<ForeignRef> {
    let Value::Object(object) = value else {
        return None;
    };
    object
        .class_name()
        .is(class)
        .then(|| object.tcp_authority().cloned())
        .flatten()
}

#[cfg(test)]
mod tests;
