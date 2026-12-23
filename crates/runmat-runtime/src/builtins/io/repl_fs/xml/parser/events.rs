//! Well-formed XML events projected into the existing lightweight node model.

use super::*;
use quick_xml::events::{BytesStart, Event};
use quick_xml::Reader;

use super::reader::CooperativeXmlBuf;
use super::{attributes, decode};

pub(in crate::builtins::io::repl_fs::xml) async fn parse_xml_document_with_context(
    text: &str,
    cooperation: &mut XmlCooperation,
) -> BuiltinResult<XmlNode> {
    parse_xml_document_with_depth(text, cooperation, usize::MAX).await
}

pub(in crate::builtins::io::repl_fs::xml) async fn parse_xml_document_with_depth(
    text: &str,
    cooperation: &mut XmlCooperation,
    maximum_depth: usize,
) -> BuiltinResult<XmlNode> {
    parse_events(text, cooperation, maximum_depth)
        .await
        .map_err(|error| {
            if cooperation.is_execution_error(&error) {
                return error;
            }
            let operation = cooperation.operation();
            let message = error
                .message()
                .replace("xmlread:", &format!("{}:", operation.name()));
            build_runtime_error(message)
                .with_identifier(operation.identifier(XmlDiagnosticKind::MalformedXml))
                .with_builtin(operation.name())
                .with_source(error)
                .build()
        })
}

async fn parse_events(
    text: &str,
    cooperation: &mut XmlCooperation,
    maximum_depth: usize,
) -> BuiltinResult<XmlNode> {
    let source = CooperativeXmlBuf::new(text.as_bytes(), cooperation.budget_owner());
    let mut reader = Reader::from_reader(source);
    reader.config_mut().check_end_names = true;
    reader.config_mut().allow_unmatched_ends = false;
    reader.config_mut().check_comments = true;
    reader.config_mut().trim_text(false);
    let mut event_buf = Vec::new();
    // The reader may grow this for a single large event; do not eagerly retain
    // another full-document allocation before it has seen any XML.
    event_buf
        .try_reserve_exact(text.len().min(4096))
        .map_err(|error| {
            build_runtime_error("xmlread: cannot reserve XML event storage")
                .with_builtin("xmlread")
                .with_source(error)
                .build()
        })?;
    let mut stack = Vec::<XmlNode>::new();
    let mut root = None;
    let mut declaration_seen = false;
    let mut declaration_position_open = true;
    loop {
        let event = match reader.read_event_into_async(&mut event_buf).await {
            Ok(event) => event,
            Err(error) => {
                return Err(match reader.get_mut().take_execution_error() {
                    Some(execution) => cooperation.execution_error(execution),
                    None => quick_xml_error(error, cooperation),
                });
            }
        };
        if matches!(&event, Event::Start(_) | Event::Empty(_)) && stack.len() >= maximum_depth {
            return Err(malformed(
                "element nesting exceeds the selected metadata schema",
            ));
        }
        match event {
            Event::Start(start) => {
                declaration_position_open = false;
                if stack.is_empty() && root.is_some() {
                    return Err(malformed("multiple root elements"));
                }
                stack.push(node_from_start(&start, cooperation).await?);
            }
            Event::Empty(start) => {
                declaration_position_open = false;
                if stack.is_empty() && root.is_some() {
                    return Err(malformed("multiple root elements"));
                }
                let node = node_from_start(&start, cooperation).await?;
                attach(&mut stack, &mut root, node)?;
            }
            Event::End(_) => {
                declaration_position_open = false;
                let node = stack
                    .pop()
                    .ok_or_else(|| malformed("unexpected closing tag"))?;
                attach(&mut stack, &mut root, node)?;
            }
            Event::Text(content) => {
                declaration_position_open = false;
                append_text(&mut stack, content.as_ref(), cooperation).await?;
            }
            Event::CData(content) => {
                declaration_position_open = false;
                if stack.is_empty() {
                    return Err(malformed("CDATA outside the root element"));
                }
                append_text(&mut stack, content.as_ref(), cooperation).await?;
            }
            Event::GeneralRef(reference) => {
                declaration_position_open = false;
                let node = stack
                    .last_mut()
                    .ok_or_else(|| malformed("entity outside the root element"))?;
                decode::append_reference(node.text_run()?, reference.as_ref(), cooperation).await?;
            }
            Event::Comment(comment) => {
                declaration_position_open = false;
                if let Some(node) = stack.last_mut() {
                    let mut text = String::new();
                    decode::append_text_bytes(&mut text, comment.as_ref(), cooperation).await?;
                    node.push_content(XmlContent::Comment(text))?;
                }
            }
            Event::PI(instruction) => {
                declaration_position_open = false;
                if instruction.target().eq_ignore_ascii_case(b"xml") {
                    return Err(malformed("XML processing-instruction target is reserved"));
                }
                let target = attributes::name(instruction.target(), cooperation).await?;
                if let Some(node) = stack.last_mut() {
                    let mut content = String::new();
                    decode::append_text_bytes(&mut content, instruction.content(), cooperation)
                        .await?;
                    node.push_content(XmlContent::ProcessingInstruction { target, content })?;
                }
            }
            Event::Decl(declaration) => {
                if declaration_seen || !declaration_position_open {
                    return Err(malformed("XML declaration must be first"));
                }
                declaration::parse(&declaration, cooperation).await?;
                declaration_seen = true;
                declaration_position_open = false;
            }
            Event::DocType(_) => return Err(malformed("DTD declarations are not supported")),
            Event::Eof => break,
        }
        event_buf.clear();
        cooperation.completed(0).await?;
    }
    if let Some(open) = stack.last() {
        return Err(malformed(&format!("unclosed tag <{}>", open.name)));
    }
    root.ok_or_else(|| malformed("no root element"))
}

async fn node_from_start(
    start: &BytesStart<'_>,
    cooperation: &mut XmlCooperation,
) -> BuiltinResult<XmlNode> {
    let name = attributes::name(start.name().as_ref(), cooperation).await?;
    let attributes = attributes::parse(start.attributes_raw(), cooperation).await?;
    Ok(XmlNode::new(name, attributes))
}

async fn append_text(
    stack: &mut [XmlNode],
    text: &[u8],
    cooperation: &mut XmlCooperation,
) -> BuiltinResult<()> {
    let Some(node) = stack.last_mut() else {
        for chunk in text.chunks(4096) {
            if !chunk
                .iter()
                .all(|byte| matches!(byte, b' ' | b'\t' | b'\r' | b'\n'))
            {
                return Err(malformed("text outside the root element"));
            }
            cooperation.completed(chunk.len()).await?;
        }
        return Ok(());
    };
    decode::append_text_bytes(node.text_run()?, text, cooperation).await
}

fn attach(stack: &mut [XmlNode], root: &mut Option<XmlNode>, node: XmlNode) -> BuiltinResult<()> {
    if let Some(parent) = stack.last_mut() {
        parent.push_content(XmlContent::Element(node))?;
    } else if root.replace(node).is_some() {
        return Err(malformed("multiple root elements"));
    }
    Ok(())
}

fn malformed(reason: &str) -> RuntimeError {
    compat_error("xmlread", format!("xmlread: malformed XML ({reason})"))
}

fn malformed_source(
    reason: &str,
    source: impl crate::runtime_error::RuntimeErrorSourceBound,
) -> RuntimeError {
    build_runtime_error(format!("xmlread: malformed XML ({reason})"))
        .with_builtin("xmlread")
        .with_source(source)
        .build()
}

pub(super) fn quick_xml_error(
    error: quick_xml::Error,
    cooperation: &XmlCooperation,
) -> RuntimeError {
    let mut cause: Option<&(dyn std::error::Error + 'static)> = Some(&error);
    while let Some(current) = cause {
        if let Some(execution) = current.downcast_ref::<crate::execution::ExecutionServiceError>() {
            return cooperation.execution_error(execution.clone());
        }
        cause = current.source();
    }
    malformed_source("invalid XML syntax", error)
}

#[cfg(test)]
#[path = "events_tests.rs"]
mod tests;
