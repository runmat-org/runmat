//! Construct MATLAB identifiers without imposing uniqueness.
use crate::builtins::common::identifiers::{
    is_matlab_keyword, is_valid_varname, MATLAB_NAME_LENGTH_MAX,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_builtins::{
    BuiltinErrorDescriptor, MAKE_VALID_NAME_DESCRIPTOR, MAKE_VALID_NAME_ERROR_INTERNAL as INTERNAL,
    MAKE_VALID_NAME_ERROR_INVALID_INPUT as INPUT, MAKE_VALID_NAME_ERROR_INVALID_OPTION as OPTION,
    MAKE_VALID_NAME_ERROR_TOO_MANY_OUTPUTS,
};
use runmat_value::{
    decode_utf16_code_units, CellArray, CharArray, LogicalArray, StringArray, Value,
};
use std::fmt::Write;
const NAME: &str = "matlab.lang.makeValidName";

fn error(d: &'static BuiltinErrorDescriptor) -> RuntimeError {
    let mut e = build_runtime_error(d.message).with_builtin(NAME);
    if let Some(id) = d.identifier {
        e = e.with_identifier(id);
    }
    e.build()
}

fn scalar(v: &Value) -> BuiltinResult<String> {
    match v {
        Value::CharArray(c) if c.rows <= 1 && c.shape.iter().skip(2).all(|&d| d == 1) => {
            decode_utf16_code_units(c.data()).map_err(|_| error(&INPUT))
        }
        Value::String(s) => s.as_str().map(str::to_owned).ok_or_else(|| error(&INPUT)),
        Value::StringArray(a) if a.data().len() == 1 => a.data()[0]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| error(&INPUT)),
        _ => Err(error(&INPUT)),
    }
}

#[derive(Default)]
enum Replacement {
    #[default]
    Underscore,
    Delete,
    Hex,
}
struct Options {
    style: Replacement,
    prefix: String,
}
impl Options {
    fn parse(args: &crate::call::BuiltinArguments) -> BuiltinResult<Self> {
        let mut options = Self {
            style: Replacement::default(),
            prefix: "x".into(),
        };
        let mut pairs = args.iter();
        while let Some(key) = pairs.next() {
            let val = scalar(pairs.next().ok_or_else(|| error(&OPTION))?)?;
            match scalar(key)?.to_ascii_lowercase().as_str() {
                "prefix" if is_valid_varname(&val) => options.prefix = val,
                "replacementstyle" => {
                    options.style = match val.to_ascii_lowercase().as_str() {
                        "underscore" => Replacement::Underscore,
                        "hex" => Replacement::Hex,
                        "delete" => Replacement::Delete,
                        _ => return Err(error(&OPTION)),
                    }
                }
                _ => return Err(error(&OPTION)),
            }
        }
        Ok(options)
    }
    fn convert(&self, raw: &str) -> String {
        let mut name = String::new();
        let mut upper = false;
        for ch in raw.chars() {
            if ch.is_whitespace() {
                upper = true;
                continue;
            }
            if ch.is_ascii_alphanumeric() || ch == '_' {
                name.push(if upper { ch.to_ascii_uppercase() } else { ch });
            } else {
                match self.style {
                    Replacement::Underscore => name.push('_'),
                    Replacement::Delete => {}
                    Replacement::Hex => {
                        for unit in ch.encode_utf16(&mut [0; 2]) {
                            write!(name, "0x{unit:02X}").expect("writing to a String");
                        }
                    }
                }
            }
            upper = false;
            if name.len() >= MATLAB_NAME_LENGTH_MAX {
                break;
            }
        }
        if is_matlab_keyword(&name) {
            name[..1].make_ascii_uppercase();
            name.insert_str(0, &self.prefix);
        } else if !name.starts_with(|ch: char| ch.is_ascii_alphabetic()) {
            name.insert_str(0, &self.prefix);
        }
        name.truncate(MATLAB_NAME_LENGTH_MAX);
        name
    }
}

#[runmat_macros::runtime_builtin(
    name = "matlab.lang.makeValidName",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::core::make_valid_name"
)]
async fn make_valid_name_builtin(
    input: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs(
        &MAKE_VALID_NAME_DESCRIPTOR,
        &MAKE_VALID_NAME_ERROR_TOO_MANY_OUTPUTS,
        NAME,
    )?;
    let options = Options::parse(&rest)?;
    let mut changes = Vec::new();
    let mut convert = |s: &str| {
        let name = options.convert(s);
        changes.push(u8::from(name != s));
        name
    };
    let (out, shape) = match input {
        Value::Cell(c) => {
            let shape = c.shape().to_vec();
            let data = c.into_column_major().map_err(|_| error(&INTERNAL))?;
            let mut names = Vec::with_capacity(data.len());
            for v in &data {
                if !matches!(v, Value::CharArray(_)) {
                    return Err(error(&INPUT));
                }
                names.push(Value::CharArray(CharArray::new_row(&convert(&scalar(v)?))));
            }
            (
                Value::Cell(
                    CellArray::from_column_major(names, shape.clone())
                        .map_err(|_| error(&INTERNAL))?,
                ),
                shape,
            )
        }
        Value::StringArray(a) => {
            let (data, shape, _, _) = a.into_parts();
            let mut names = Vec::with_capacity(data.len());
            for s in data.iter() {
                names.push(convert(s.as_str().ok_or_else(|| error(&INPUT))?));
            }
            (
                Value::StringArray(
                    StringArray::new(names, shape.to_vec()).map_err(|_| error(&INTERNAL))?,
                ),
                shape.to_vec(),
            )
        }
        v => {
            let name = convert(&scalar(&v)?);
            (
                if matches!(v, Value::String(_)) {
                    Value::string(name)
                } else {
                    Value::CharArray(CharArray::new_row(&name))
                },
                vec![1, 1],
            )
        }
    };
    if let Some(count) = crate::output_count::current_output_count() {
        let flags =
            Value::LogicalArray(LogicalArray::new(changes, shape).map_err(|_| error(&INTERNAL))?);
        Ok(crate::output_count::output_list_with_padding(
            count,
            vec![out, flags],
        ))
    } else {
        Ok(out)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn styles_prefix_keywords_and_length() {
        let args = [
            Value::string("Prefix"),
            Value::string("m_"),
            Value::string("ReplacementStyle"),
            Value::string("hex"),
        ];
        let args = crate::call::BuiltinArguments::from_borrowed(&args, None).unwrap();
        let mut opt = Options::parse(&args).unwrap();
        assert_eq!(opt.convert("1st order"), "m_1stOrder");
        assert_eq!(opt.convert("A/B"), "A0x2FB");
        opt.style = Replacement::Delete;
        assert_eq!(opt.convert("#abc"), "abc");
        assert_eq!(opt.convert(""), "m_");
        assert_eq!(opt.convert("for"), "m_For");
        assert_eq!(
            opt.convert(&"a".repeat(MATLAB_NAME_LENGTH_MAX + 1)).len(),
            MATLAB_NAME_LENGTH_MAX
        );
    }
}
