//! Decode only bounded JSON metadata, without invoking Keras deserialization.
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Number, Value};
use std::fmt;

use super::{invalid, unsupported, BuiltinResult, MAX_CONFIG_BYTES};

pub(super) fn decode(bytes: &[u8]) -> BuiltinResult<Value> {
    if bytes.is_empty() || bytes.len() > MAX_CONFIG_BYTES {
        return Err(invalid("Keras JSON model size exceeds the admitted extent"));
    }
    if bytes.starts_with(b"\x89HDF\r\n\x1a\n") {
        return Err(unsupported("HDF5 is not a Keras JSON architecture"));
    }
    if bytes.starts_with(b"PK\x03\x04") {
        return Err(unsupported(
            "a .keras ZIP archive is not a Keras JSON architecture",
        ));
    }
    let Strict(value) = serde_json::from_slice(bytes)
        .map_err(|error| invalid(format!("malformed Keras architecture JSON: {error}")))?;
    Ok(value)
}

/// serde_json retains its nesting guard. Reject duplicate object members
/// before interpreting fields so a second declaration cannot replace a port
/// name, activation, or shape during admission.
struct Strict(Value);

impl<'de> Deserialize<'de> for Strict {
    fn deserialize<D: Deserializer<'de>>(decoder: D) -> Result<Self, D::Error> {
        decoder.deserialize_any(StrictVisitor)
    }
}

struct StrictVisitor;

impl<'de> Visitor<'de> for StrictVisitor {
    type Value = Strict;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a Keras JSON value")
    }

    fn visit_unit<E: de::Error>(self) -> Result<Strict, E> {
        Ok(Strict(Value::Null))
    }

    fn visit_bool<E: de::Error>(self, value: bool) -> Result<Strict, E> {
        Ok(Strict(Value::Bool(value)))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Strict, E> {
        self.visit_string(value.to_owned())
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Strict, E> {
        Ok(Strict(Value::String(value)))
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Strict, E> {
        Ok(Strict(Value::Number(value.into())))
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Strict, E> {
        Ok(Strict(Value::Number(value.into())))
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Strict, E> {
        Number::from_f64(value)
            .map(|value| Strict(Value::Number(value)))
            .ok_or_else(|| E::custom("nonfinite JSON number"))
    }

    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<Strict, S::Error> {
        let mut values = Vec::new();
        while let Some(Strict(value)) = seq.next_element()? {
            values.push(value);
        }
        Ok(Strict(Value::Array(values)))
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Strict, M::Error> {
        let mut values = Map::new();
        while let Some((key, Strict(value))) = map.next_entry::<String, Strict>()? {
            if values.insert(key.clone(), value).is_some() {
                return Err(de::Error::custom(format!("duplicate member '{key}'")));
            }
        }
        Ok(Strict(Value::Object(values)))
    }
}
