//! Prepared public request-option names shared by webread and webwrite.

use runmat_builtins::WebOptionField;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum RequestOptionName {
    Field(WebOptionField),
    Query(String),
}

impl RequestOptionName {
    pub(super) fn decode(name: &str) -> Self {
        match WebOptionField::decode(name) {
            // PreparedApiKey owns these only in the leading options structure.
            // Elsewhere, their original spelling remains an ordinary query name.
            Some(WebOptionField::KeyName | WebOptionField::KeyValue) => {
                Self::Query(name.to_owned())
            }
            Some(field) => Self::Field(field),
            None => Self::Query(name.to_owned()),
        }
    }
}

/// In argument order, matching the leading struct's ordered fields and each
/// trailing pair. A resident name is decoded only after its owning gather.
#[derive(Default)]
pub(super) struct PreparedRequestNames {
    pub(super) struct_fields: Vec<(String, RequestOptionName)>,
    pub(super) pair_fields: Vec<Option<RequestOptionName>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_api_key_spellings_remain_query_names() {
        assert_eq!(
            RequestOptionName::decode("KeyName"),
            RequestOptionName::Query("KeyName".into())
        );
        assert_eq!(
            RequestOptionName::decode("Timeout"),
            RequestOptionName::Field(WebOptionField::Timeout)
        );
    }
}

/// String matrices store all names first, then all values, in column order.
pub(super) fn string_headers(
    array: &runmat_value::StringArray,
) -> Result<Vec<(String, String)>, &'static str> {
    let [rows, 2] = array.shape.as_slice() else {
        return Err("HeaderFields must have exactly two columns");
    };
    if rows.checked_mul(2) != Some(array.data().len()) {
        return Err("invalid HeaderFields dimensions");
    }
    let (names, values) = array.data().split_at(*rows);
    names
        .iter()
        .zip(values)
        .map(|(name, value)| {
            let name = name.as_str().ok_or("missing header name")?;
            let value = value.as_str().ok_or("missing header value")?;
            if name.trim().is_empty() || value.trim().is_empty() {
                return Err("header names and values must not be empty");
            }
            if name.contains(['\r', '\n']) || value.contains(['\r', '\n']) {
                return Err("header names and values must not contain line breaks");
            }
            Ok((name.to_owned(), value.to_owned()))
        })
        .collect()
}
