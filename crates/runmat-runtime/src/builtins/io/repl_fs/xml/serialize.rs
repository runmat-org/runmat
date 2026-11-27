use super::names::XmlName;
use super::output::XmlSink;
use super::*;
use runmat_value::NumericScalar;

#[async_recursion::async_recursion(?Send)]
pub(super) async fn serialize_xml_value(
    value: &Value,
    cooperation: &mut XmlCooperation,
) -> BuiltinResult<String> {
    cooperation.completed(1).await?;
    match value {
        Value::String(runmat_value::StringElement::Text(text)) => {
            cooperation.completed(text.len()).await?;
            Ok(text.as_str().to_owned())
        }
        Value::StringArray(_) | Value::CharArray(_) => {
            let text = scalar_text(value, "xmlwrite", "document")?;
            cooperation.completed(text.len()).await?;
            Ok(text)
        }
        Value::Object(object) if object.class_name().is(XML_DOCUMENT_CLASS) => {
            let element = object.properties().get("DocumentElement").ok_or_else(|| {
                compat_error(
                    "xmlwrite",
                    "xmlwrite: document object has no serializable DocumentElement",
                )
            })?;
            let prefix = match object.properties().get("Text") {
                Some(Value::String(runmat_value::StringElement::Text(source))) => {
                    super::parser::document_declaration_prefix(source, cooperation).await?
                }
                _ => None,
            };
            let tree = serialize_xml_value(element, cooperation).await?;
            if let Some(mut prefix) = prefix {
                prefix.try_reserve(tree.len()).map_err(|error| {
                    build_runtime_error("xmlwrite: cannot reserve document serialization")
                        .with_builtin("xmlwrite")
                        .with_source(error)
                        .build()
                })?;
                prefix.push_str(&tree);
                Ok(prefix)
            } else {
                Ok(tree)
            }
        }
        Value::Object(object) if object.class_name().is(XML_ELEMENT_CLASS) => {
            serialize_xml_element_object(object, cooperation).await
        }
        Value::Struct(st) => {
            let mut output = XmlSink::buffer();
            StructXmlStyle::default()
                .write_struct("root", st.fields.iter(), 0, &mut output, cooperation)
                .await?;
            Ok(output.into_string())
        }
        _ => Err(compat_error(
            "xmlwrite",
            "xmlwrite: expected XML document, XML element, XML text, or scalar struct",
        )),
    }
}

async fn serialize_xml_element_object(
    object: &ObjectInstance,
    cooperation: &mut XmlCooperation,
) -> BuiltinResult<String> {
    let name = object
        .properties()
        .get("TagName")
        .or_else(|| object.properties().get("NodeName"))
        .ok_or_else(|| compat_error("xmlwrite", "xmlwrite: element object is missing TagName"))
        .and_then(|value| scalar_text(value, "xmlwrite", "TagName"))?;
    let attrs = match object.properties().get("Attributes") {
        None => None,
        Some(Value::Struct(st)) => Some(st),
        Some(_) => {
            return Err(compat_error(
                "xmlwrite",
                "xmlwrite: Attributes must be a scalar struct",
            ))
        }
    };
    let text = match object.properties().get("TextContent") {
        None => String::new(),
        Some(value) => scalar_text(value, "xmlwrite", "TextContent")?,
    };
    let children = match object.properties().get("ChildNodes") {
        None => &[][..],
        Some(Value::Cell(cell)) => cell.data_owner().as_slice(),
        Some(_) => {
            return Err(compat_error(
                "xmlwrite",
                "xmlwrite: ChildNodes must be a cell array",
            ))
        }
    };
    let name = XmlName::parse(&name)?;
    let mut out = format!("<{name}");
    if let Some(attrs) = attrs {
        for (name, value) in &attrs.fields {
            cooperation.completed(name.len()).await?;
            let value = scalar_text(value, "xmlwrite", "attribute value")?;
            out.push_str(&format!(
                " {}=\"{}\"",
                XmlName::parse(name)?,
                xml_attr_escape(&value, cooperation).await?
            ));
        }
    }
    if text.trim().is_empty() && children.is_empty() {
        out.push_str("/>");
        return Ok(out);
    }
    out.push('>');
    out.push_str(&xml_text_escape(text.trim(), cooperation).await?);
    for child in children {
        out.push_str(&serialize_xml_value(child, cooperation).await?);
    }
    out.push_str(&format!("</{name}>"));
    Ok(out)
}

#[derive(Default)]
pub(super) struct StructXmlStyle<'a> {
    pub(super) pretty: bool,
    pub(super) attribute_suffix: Option<&'a str>,
}

impl StructXmlStyle<'_> {
    fn indent(&self, out: &mut XmlSink<'_, '_>, depth: usize) {
        if self.pretty {
            for _ in 0..depth {
                out.push_str("    ");
            }
        }
    }

    fn newline(&self, out: &mut XmlSink<'_, '_>) {
        if self.pretty {
            out.push('\n');
        }
    }

    fn attribute_name<'a>(&self, name: &'a str) -> Option<&'a str> {
        self.attribute_suffix
            .filter(|suffix| !suffix.is_empty())
            .and_then(|suffix| name.strip_suffix(suffix))
    }

    fn field_text(&self, value: &Value) -> BuiltinResult<String> {
        if self.attribute_suffix.is_some() {
            match value {
                Value::Num(number) if number.is_nan() => return Ok(String::new()),
                Value::String(runmat_value::StringElement::Missing) => return Ok(String::new()),
                Value::StringArray(array)
                    if array.data().len() == 1
                        && array.data()[0] == runmat_value::StringElement::Missing =>
                {
                    return Ok(String::new());
                }
                Value::LogicalArray(array) if array.data.len() == 1 => {
                    return Ok((array.data[0] != 0).to_string());
                }
                Value::Tensor(tensor) if tensor.is_empty() => return Ok(String::new()),
                Value::LogicalArray(array) if array.data.is_empty() => return Ok(String::new()),
                Value::StringArray(array) if array.data().is_empty() => return Ok(String::new()),
                Value::Cell(cell) if cell.data().is_empty() => return Ok(String::new()),
                Value::Tensor(tensor) if tensor.len() == 1 => {
                    return Ok(numeric_xml_text(
                        tensor.numeric_value_at(0).expect("scalar tensor"),
                    ));
                }
                _ => {}
            }
        }
        scalar_xml_text(value)
    }

    pub(super) async fn write_struct<'a>(
        &self,
        name: &str,
        fields: impl Iterator<Item = (&'a str, &'a Value)> + Clone,
        depth: usize,
        out: &mut XmlSink<'_, '_>,
        cooperation: &mut XmlCooperation,
    ) -> BuiltinResult<()> {
        use std::fmt::Write as _;
        cooperation.completed(name.len()).await?;
        let name = XmlName::parse(name)?;
        self.indent(out, depth);
        let _ = write!(out, "<{name}");
        for (key, value) in fields.clone() {
            if let Some(attribute) = self.attribute_name(key) {
                cooperation.completed(key.len()).await?;
                let _ = write!(out, " {}=\"", XmlName::parse(attribute)?);
                escape_into(&self.field_text(value)?, true, out, cooperation).await?;
                out.push('"');
            }
        }
        out.push('>');
        let mut children = false;
        for (key, value) in fields {
            if self.attribute_name(key).is_none() {
                if !children {
                    self.newline(out);
                    children = true;
                }
                self.write_field(key, value, depth + 1, out, cooperation)
                    .await?;
            }
        }
        if children {
            self.indent(out, depth);
        }
        let _ = write!(out, "</{name}>");
        self.newline(out);
        out.flush_full(cooperation).await
    }

    #[async_recursion::async_recursion(?Send)]
    async fn write_field(
        &self,
        name: &str,
        value: &Value,
        depth: usize,
        out: &mut XmlSink<'_, '_>,
        cooperation: &mut XmlCooperation,
    ) -> BuiltinResult<()> {
        cooperation.completed(name.len()).await?;
        let name = XmlName::parse(name)?;
        match value {
            Value::Struct(st) => {
                self.write_struct(name.as_str(), st.fields.iter(), depth, out, cooperation)
                    .await
            }
            Value::StructArray(array) if self.attribute_suffix.is_some() => {
                for element in array.elements() {
                    self.write_struct(
                        name.as_str(),
                        element.fields.iter(),
                        depth,
                        out,
                        cooperation,
                    )
                    .await?;
                }
                Ok(())
            }
            Value::StringArray(array)
                if self.attribute_suffix.is_some()
                    && repeated_xml_vector(array.data().len(), &array.shape) =>
            {
                for element in array.data() {
                    let text = match element {
                        runmat_value::StringElement::Text(text) => text.as_str(),
                        runmat_value::StringElement::Missing => "",
                    };
                    self.write_text_field(&name, text, depth, out, cooperation)
                        .await?;
                }
                Ok(())
            }
            Value::Tensor(tensor)
                if self.attribute_suffix.is_some()
                    && repeated_xml_vector(tensor.len(), tensor.shape()) =>
            {
                for index in 0..tensor.len() {
                    let value = tensor.numeric_value_at(index).expect("tensor element");
                    let text = numeric_xml_text(value);
                    self.write_text_field(&name, &text, depth, out, cooperation)
                        .await?;
                }
                Ok(())
            }
            Value::LogicalArray(array)
                if self.attribute_suffix.is_some()
                    && repeated_xml_vector(array.len(), &array.shape) =>
            {
                for &value in array.data.iter() {
                    let text = if value == 0 { "false" } else { "true" };
                    self.write_text_field(&name, text, depth, out, cooperation)
                        .await?;
                }
                Ok(())
            }
            Value::Cell(cell) if !cell.data().is_empty() => {
                for value in cell.iter_column_major() {
                    self.write_field(name.as_str(), value, depth, out, cooperation)
                        .await?;
                }
                Ok(())
            }
            _ => {
                let text = self.field_text(value)?;
                self.write_text_field(&name, &text, depth, out, cooperation)
                    .await
            }
        }
    }

    async fn write_text_field(
        &self,
        name: &XmlName<'_>,
        text: &str,
        depth: usize,
        out: &mut XmlSink<'_, '_>,
        cooperation: &mut XmlCooperation,
    ) -> BuiltinResult<()> {
        use std::fmt::Write as _;
        // Account for repeated empty/missing strings as well as long leaves.
        cooperation.completed(name.as_str().len()).await?;
        self.indent(out, depth);
        let _ = write!(out, "<{name}>");
        escape_into(text, false, out, cooperation).await?;
        let _ = write!(out, "</{name}>");
        self.newline(out);
        out.flush_full(cooperation).await
    }
}

// A nonscalar array becomes one sibling element per value in column-major
// order. XML siblings carry sequence order only, so a matrix or N-D array
// reads back as a vector of its elements.
fn repeated_xml_vector(len: usize, _shape: &[usize]) -> bool {
    len > 1
}

fn numeric_xml_text(value: NumericScalar) -> String {
    match value {
        NumericScalar::F32(n) if n.is_nan() => String::new(),
        NumericScalar::F64(n) if n.is_nan() => String::new(),
        NumericScalar::F32(n) => n.to_string(),
        NumericScalar::F64(n) => n.to_string(),
        integer => integer
            .into_int_value()
            .expect("integer scalar")
            .decimal_string(),
    }
}

pub(super) fn scalar_xml_text(value: &Value) -> BuiltinResult<String> {
    match value {
        Value::String(_) | Value::CharArray(_) | Value::StringArray(_) => {
            scalar_text(value, "xmlwrite", "struct field")
        }
        Value::Num(number) => Ok(number.to_string()),
        Value::Int(number) => Ok(number.decimal_string()),
        Value::Bool(flag) => Ok(flag.to_string()),
        _ => Err(compat_error(
            "xmlwrite",
            "xmlwrite: struct XML fields must contain scalar text or nested structs",
        )),
    }
}

/// The entity or character reference that replaces `ch` in text content
/// (`attribute == false`) or in a double-quoted attribute value.
fn escaped_char(ch: char, attribute: bool) -> Option<&'static str> {
    match ch {
        '&' => Some("&amp;"),
        '<' => Some("&lt;"),
        '>' => Some("&gt;"),
        // XML 1.0 EOL handling changes a literal CR to LF. A character
        // reference preserves the original code point.
        '\r' => Some("&#xD;"),
        '"' if attribute => Some("&quot;"),
        '\'' if attribute => Some("&apos;"),
        // Attribute-value normalization maps literal whitespace to
        // spaces, but does not rewrite a referenced code point.
        '\t' if attribute => Some("&#x9;"),
        '\n' if attribute => Some("&#xA;"),
        _ => None,
    }
}

/// Escape `value` into the sink, handing full buffers to its stage so a long
/// text leaf is never copied whole.
async fn escape_into(
    value: &str,
    attribute: bool,
    out: &mut XmlSink<'_, '_>,
    cooperation: &mut XmlCooperation,
) -> BuiltinResult<()> {
    let mut completed = 0usize;
    for ch in value.chars() {
        validate_xml_character(ch)?;
        completed += ch.len_utf8();
        match escaped_char(ch, attribute) {
            Some(reference) => out.push_str(reference),
            None => out.push(ch),
        }
        if completed >= 4096 {
            cooperation.completed(completed).await?;
            completed = 0;
            out.flush_full(cooperation).await?;
        }
    }
    cooperation.completed(completed).await
}

async fn xml_text_escape(value: &str, cooperation: &mut XmlCooperation) -> BuiltinResult<String> {
    let mut out = XmlSink::buffer();
    escape_into(value, false, &mut out, cooperation).await?;
    Ok(out.into_string())
}

async fn xml_attr_escape(value: &str, cooperation: &mut XmlCooperation) -> BuiltinResult<String> {
    let mut out = XmlSink::buffer();
    escape_into(value, true, &mut out, cooperation).await?;
    Ok(out.into_string())
}

// XML 1.0 Char production. Rust chars already exclude surrogate code points.
fn validate_xml_character(ch: char) -> BuiltinResult<()> {
    if matches!(ch, '\u{9}' | '\u{A}' | '\u{D}' | '\u{20}'..='\u{D7FF}'
        | '\u{E000}'..='\u{FFFD}' | '\u{10000}'..='\u{10FFFF}')
    {
        Ok(())
    } else {
        Err(compat_error("xmlwrite", "xmlwrite: invalid XML character"))
    }
}

#[cfg(test)]
#[path = "serialize/tests.rs"]
mod tests;
