//! Compact serde encoding for opaque byte payloads in execution requests.
//!
//! A plain `Vec<u8>` serializes as a JSON array of numbers, which costs about
//! four bytes per payload byte. Executable units, retained units and bundle
//! archives travel in JSON job requests, so those fields use canonical
//! standard base64 (with padding) in human-readable formats and native byte
//! strings in binary formats. Decoding rejects any base64 text that does not
//! re-encode to the same string, so each payload has one wire spelling.

use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde::de::{Error as _, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serializer};

/// Length of the canonical base64 text (with padding) that carries `bytes` payload bytes in a
/// human-readable format. The canonical contract codec is human-readable, so a payload of
/// `bytes` bytes occupies one text string of this length there.
pub const fn text_len(bytes: usize) -> usize {
    bytes.div_ceil(3).saturating_mul(4)
}

/// Serialize one byte payload.
pub fn serialize<S: Serializer>(value: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
    if serializer.is_human_readable() {
        serializer.serialize_str(&STANDARD.encode(value))
    } else {
        serializer.serialize_bytes(value)
    }
}

/// Deserialize one byte payload written by [`serialize`].
pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<u8>, D::Error> {
    if deserializer.is_human_readable() {
        let text = std::borrow::Cow::<'de, str>::deserialize(deserializer)?;
        decode_canonical(&text).map_err(D::Error::custom)
    } else {
        deserializer.deserialize_byte_buf(ByteBufVisitor)
    }
}

fn decode_canonical(text: &str) -> Result<Vec<u8>, &'static str> {
    runmat_gc_api::safepoint_poll();
    let bytes = STANDARD
        .decode(text)
        .map_err(|_| "byte payload is not standard base64")?;
    if STANDARD.encode(&bytes) != text {
        return Err("byte payload is not canonical base64");
    }
    Ok(bytes)
}

struct ByteBufVisitor;

impl<'de> Visitor<'de> for ByteBufVisitor {
    type Value = Vec<u8>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("a byte string")
    }

    fn visit_bytes<E: serde::de::Error>(self, value: &[u8]) -> Result<Vec<u8>, E> {
        Ok(value.to_vec())
    }

    fn visit_byte_buf<E: serde::de::Error>(self, value: Vec<u8>) -> Result<Vec<u8>, E> {
        Ok(value)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Vec<u8>, A::Error> {
        let mut bytes = Vec::with_capacity(sequence.size_hint().unwrap_or(0).min(1 << 20));
        while let Some(byte) = sequence.next_element::<u8>()? {
            bytes.push(byte);
        }
        Ok(bytes)
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
struct Wire(#[serde(with = "crate::wire_bytes")] Vec<u8>);

#[derive(serde::Serialize)]
#[serde(transparent)]
struct WireRef<'a>(#[serde(serialize_with = "serialize")] &'a [u8]);

/// Compact encoding for an ordered list of byte payloads.
pub mod list {
    use super::*;
    use serde::ser::SerializeSeq;

    pub fn serialize<S: Serializer>(value: &[Vec<u8>], serializer: S) -> Result<S::Ok, S::Error> {
        let mut sequence = serializer.serialize_seq(Some(value.len()))?;
        for bytes in value {
            sequence.serialize_element(&WireRef(bytes))?;
        }
        sequence.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Vec<u8>>, D::Error> {
        Ok(Vec::<Wire>::deserialize(deserializer)?
            .into_iter()
            .map(|wire| wire.0)
            .collect())
    }
}

/// Compact encoding for an ordered list of optional byte payloads.
pub mod optional_list {
    use super::*;
    use serde::ser::SerializeSeq;

    pub fn serialize<S: Serializer>(
        value: &[Option<Vec<u8>>],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut sequence = serializer.serialize_seq(Some(value.len()))?;
        for bytes in value {
            sequence.serialize_element(&bytes.as_deref().map(WireRef))?;
        }
        sequence.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Option<Vec<u8>>>, D::Error> {
        Ok(Vec::<Option<Wire>>::deserialize(deserializer)?
            .into_iter()
            .map(|wire| wire.map(|wire| wire.0))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    #[derive(serde::Serialize, serde::Deserialize, Debug, PartialEq)]
    struct Payload {
        #[serde(with = "crate::wire_bytes")]
        unit: Vec<u8>,
        #[serde(with = "crate::wire_bytes::list")]
        retained: Vec<Vec<u8>>,
        #[serde(with = "crate::wire_bytes::optional_list")]
        archives: Vec<Option<Vec<u8>>>,
    }

    #[test]
    fn byte_payloads_round_trip_as_canonical_base64() {
        let payload = Payload {
            unit: (0..=255).collect(),
            retained: vec![vec![1, 2, 3], Vec::new()],
            archives: vec![None, Some(vec![255; 5])],
        };
        let json = serde_json::to_string(&payload).unwrap();
        assert!(json.contains("\"retained\":[\"AQID\",\"\"]"), "{json}");
        assert!(json.contains("\"archives\":[null,\"//////8=\"]"), "{json}");
        assert!(json.len() < 600, "{json}");
        assert_eq!(serde_json::from_str::<Payload>(&json).unwrap(), payload);
    }

    #[test]
    fn noncanonical_base64_is_rejected() {
        // "AQI=" and "AQJ=" decode to the same bytes under lenient decoders;
        // only the canonical spelling is accepted.
        let error =
            serde_json::from_str::<Payload>("{\"unit\":\"AQJ=\",\"retained\":[],\"archives\":[]}")
                .unwrap_err();
        assert!(error.to_string().contains("base64"), "{error}");
        assert!(serde_json::from_str::<Payload>(
            "{\"unit\":[1,2],\"retained\":[],\"archives\":[]}"
        )
        .is_err());
    }
}

#[cfg(test)]
mod text_len_tests {
    #[test]
    fn text_len_is_the_canonical_base64_length() {
        use base64::Engine as _;
        for bytes in [0, 1, 2, 3, 4, 47, 48, 49, 65_536, 1 << 20] {
            let payload = vec![0xa5_u8; bytes];
            assert_eq!(
                super::text_len(bytes),
                base64::engine::general_purpose::STANDARD
                    .encode(&payload)
                    .len()
            );
        }
    }
}
