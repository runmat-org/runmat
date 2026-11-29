//! MATLAB-compatible HTML text extraction helpers.
pub use runmat_builtins::{
    EXTRACT_HTML_TEXT_DESCRIPTOR, EXTRACT_HTML_TEXT_ERROR_INVALID_INPUT as ERROR_INVALID_INPUT,
    EXTRACT_HTML_TEXT_EXTRACT_HTML_BROAD_CELL_EXTENSION as EXTRACT_HTML_BROAD_CELL_EXTENSION,
    EXTRACT_HTML_TEXT_EXTRACT_HTML_CHAR_MATRIX_EXTENSION as EXTRACT_HTML_CHAR_MATRIX_EXTENSION,
    EXTRACT_HTML_TEXT_EXTRACT_HTML_EXTENSIONS as EXTRACT_HTML_EXTENSIONS,
    EXTRACT_HTML_TEXT_EXTRACT_HTML_INTEGER_AUDIT as EXTRACT_HTML_INTEGER_AUDIT,
    FIND_ELEMENT_DESCRIPTOR, FIND_ELEMENT_INTEGER_AUDIT, GET_ATTRIBUTE_DESCRIPTOR,
    GET_ATTRIBUTE_INTEGER_AUDIT,
};

use std::collections::{BTreeMap, BTreeSet};

use runmat_builtins::{HTML_TREE_BROAD_CELL_EXTENSION, HTML_TREE_CELL_OBJECT_ARRAY_EXTENSION};
pub use runmat_builtins::{HTML_TREE_DESCRIPTOR, HTML_TREE_EXTENSIONS, HTML_TREE_INTEGER_AUDIT};
use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, ObjectInstance, StringArray, Value};

use crate::builtins::strings::core::compat::{scalar_text, text_items};
use crate::{build_runtime_error, gather_if_needed_async, make_cell_with_shape, BuiltinResult};

const HTML_TREE_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("htmlTree");

fn html_error(fn_name: &str, message: impl Into<String>) -> crate::RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(fn_name);
    if let Some(identifier) = ERROR_INVALID_INPUT.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runtime_builtin(
    name = "htmlTree",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::text_analytics::html"
)]
async fn html_tree_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if args.len() != 1 {
        return Err(html_error(
            "htmlTree",
            "htmlTree: expected exactly one input",
        ));
    }
    preflight_html_tree_input(&args[0])?;
    let value = gather_if_needed_async(&args[0]).await.map_err(|err| {
        html_error(
            "htmlTree",
            format!("htmlTree: failed to gather input: {err}"),
        )
    })?;
    html_tree_value(runtime.as_ref(), value)
}

fn preflight_html_tree_input(value: &Value) -> BuiltinResult<()> {
    if numeric_or_resident(value) || contains_numeric_or_resident(value) {
        return Err(html_error(
            "htmlTree",
            "htmlTree: expected a string array, character vector, or cell array of character vectors",
        ));
    }
    if let Value::Cell(cell) = value {
        if cell
            .data()
            .iter()
            .any(|value| !matches!(value, Value::CharArray(array) if array.rows <= 1))
        {
            crate::compatibility::ensure_builtin_extension_enabled(
                &HTML_TREE_BROAD_CELL_EXTENSION,
                "htmlTree",
            )?;
        }
    }
    let nonscalar = match value {
        Value::StringArray(array) => array.data().len() != 1,
        Value::CharArray(array) => array.rows > 1,
        Value::Cell(cell) => cell.data().len() != 1,
        _ => false,
    };
    if nonscalar {
        crate::compatibility::ensure_builtin_extension_enabled(
            &HTML_TREE_CELL_OBJECT_ARRAY_EXTENSION,
            "htmlTree",
        )?;
    }
    Ok(())
}

#[runtime_builtin(
    name = "extractHTMLText",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::text_analytics::html"
)]
async fn extract_html_text_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::EXTRACT_HTML_TEXT_DESCRIPTOR,
        &runmat_builtins::EXTRACT_HTML_TEXT_ERROR_TOO_MANY_OUTPUTS,
        "extractHTMLText",
    )?;
    let work =
        super::model_admission::UnboundedModelWork::admit(runtime.as_ref(), "extractHTMLText")?;
    work.finish(
        async {
            preflight_extract_html_args(args.view())?;
            let gathered = work
                .wait(args.try_map_preserving_roots_async(
                    args.len(),
                    runtime.as_ref(),
                    async |index| work.wait(crate::gather_if_needed_async(&args[index])).await,
                ))
                .await?;
            let args = gathered.view();
            let (source, method) = parse_extract_args(args)?;
            extract_html_text_value(source, method)
        }
        .await,
    )
}

fn preflight_extract_html_args(args: crate::call::FunctionArgumentView<'_>) -> BuiltinResult<()> {
    if let Some(source) = args.first() {
        if numeric_or_resident(source) || contains_numeric_or_resident(source) {
            return Err(html_error(
                "extractHTMLText",
                "extractHTMLText: expected HTML text or htmlTree input",
            ));
        }
        if matches!(source, Value::CharArray(array) if array.rows > 1) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &EXTRACT_HTML_CHAR_MATRIX_EXTENSION,
                "extractHTMLText",
            )?;
        }
        if html_cell_is_broad(source) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &EXTRACT_HTML_BROAD_CELL_EXTENSION,
                "extractHTMLText",
            )?;
        }
    }
    for value in args.iter().skip(1) {
        if numeric_or_resident(value) || contains_numeric_or_resident(value) {
            return Err(html_error(
                "extractHTMLText",
                "extractHTMLText: option names and values must be text scalars",
            ));
        }
    }
    Ok(())
}

fn numeric_or_resident(value: &Value) -> bool {
    matches!(
        value,
        Value::Num(_)
            | Value::Int(_)
            | Value::Bool(_)
            | Value::Tensor(_)
            | Value::SparseTensor(_)
            | Value::LogicalArray(_)
            | Value::Complex(_, _)
            | Value::ComplexTensor(_)
            | Value::Symbolic(_)
            | Value::GpuTensor(_)
    )
}

fn contains_numeric_or_resident(value: &Value) -> bool {
    match value {
        Value::Cell(cell) => cell
            .data()
            .iter()
            .any(|value| numeric_or_resident(value) || contains_numeric_or_resident(value)),
        Value::Struct(value) => value
            .fields
            .values()
            .any(|value| numeric_or_resident(value) || contains_numeric_or_resident(value)),
        Value::StructArray(array) => array
            .any_value(|value| numeric_or_resident(value) || contains_numeric_or_resident(value)),
        _ => false,
    }
}

fn html_cell_is_broad(value: &Value) -> bool {
    let Value::Cell(cell) = value else {
        return false;
    };
    let contains_tree = cell.data().iter().any(is_html_tree_value);
    if contains_tree {
        cell.data().iter().any(|value| !is_html_tree_value(value))
    } else {
        cell.data()
            .iter()
            .any(|value| !matches!(value, Value::CharArray(array) if array.rows <= 1))
    }
}

#[runtime_builtin(
    name = "findElement",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::text_analytics::html"
)]
async fn find_element_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::FIND_ELEMENT_DESCRIPTOR,
        &runmat_builtins::FIND_ELEMENT_ERROR_TOO_MANY_OUTPUTS,
        "findElement",
    )?;
    let work = super::model_admission::UnboundedModelWork::admit(runtime.as_ref(), "findElement")?;
    work.finish(
        async {
            if args.len() != 2 {
                return Err(html_error(
                    "findElement",
                    "findElement: expected htmlTree and selector",
                ));
            }
            if args
                .iter()
                .any(|value| numeric_or_resident(value) || contains_numeric_or_resident(value))
            {
                return Err(html_error(
                    "findElement",
                    "findElement: expected htmlTree and textual CSS selector",
                ));
            }
            let gathered = work
                .wait(args.try_map_preserving_roots_async(
                    args.len(),
                    runtime.as_ref(),
                    async |index| work.wait(crate::gather_if_needed_async(&args[index])).await,
                ))
                .await?;
            let args = gathered.view();
            let selector = scalar_text(&args[1], "findElement")?;
            find_element_value(runtime.as_ref(), args[0].clone(), &selector)
        }
        .await,
    )
}

#[runtime_builtin(
    name = "getAttribute",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::text_analytics::html"
)]
async fn get_attribute_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::GET_ATTRIBUTE_DESCRIPTOR,
        &runmat_builtins::GET_ATTRIBUTE_ERROR_TOO_MANY_OUTPUTS,
        "getAttribute",
    )?;
    let work = super::model_admission::UnboundedModelWork::admit(runtime.as_ref(), "getAttribute")?;
    work.finish(
        async {
            if args.len() != 2 {
                return Err(html_error(
                    "getAttribute",
                    "getAttribute: expected htmlTree and attribute name",
                ));
            }
            if args
                .iter()
                .any(|value| numeric_or_resident(value) || contains_numeric_or_resident(value))
            {
                return Err(html_error(
                    "getAttribute",
                    "getAttribute: expected htmlTree and textual attribute name",
                ));
            }
            let args = args.view();
            let attr = attribute_name_text(&args[1])?;
            get_attribute_value(args[0].clone(), &attr)
        }
        .await,
    )
}

fn attribute_name_text(value: &Value) -> BuiltinResult<String> {
    if let Value::Cell(cell) = value {
        if cell.data().len() == 1 {
            if let Value::CharArray(array) = &cell.data()[0] {
                if array.rows <= 1 {
                    return scalar_text(&cell.data()[0], "getAttribute");
                }
            }
        }
        return Err(html_error(
            "getAttribute",
            "getAttribute: attribute name cell must contain one character vector",
        ));
    }
    scalar_text(value, "getAttribute")
}

fn parse_extract_args(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<(Value, ExtractionMethod)> {
    match args.len() {
        1 => Ok((args[0].clone(), ExtractionMethod::Tree)),
        3 => {
            let option = scalar_text(&args[1], "extractHTMLText")?;
            if !option.eq_ignore_ascii_case("ExtractionMethod") {
                return Err(html_error(
                    "extractHTMLText",
                    format!("extractHTMLText: unsupported option '{option}'"),
                ));
            }
            Ok((
                args[0].clone(),
                ExtractionMethod::parse(&scalar_text(&args[2], "extractHTMLText")?)?,
            ))
        }
        _ => Err(html_error(
            "extractHTMLText",
            "extractHTMLText: expected input or input with 'ExtractionMethod', method",
        )),
    }
}

fn html_tree_value(
    runtime: Option<&crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<Value> {
    if let Value::Object(object) = value {
        if object.is_class(HTML_TREE_CLASS) {
            return Ok(Value::Object(object));
        }
        return Err(html_error(
            "htmlTree",
            format!(
                "htmlTree: expected HTML text, got object {}",
                object.class_name()
            ),
        ));
    }

    let list = text_items(value, "htmlTree")?;
    let mut objects = Vec::with_capacity(list.items.len());
    for item in list.items {
        let html = item
            .as_ref()
            .map(|text| text.as_str())
            .ok_or_else(|| html_error("htmlTree", "htmlTree: HTML input must not be missing"))?;
        objects.push(parse_html_tree(html)?.into_value(runtime, None)?);
    }
    if objects.len() == 1 {
        Ok(objects.remove(0))
    } else {
        make_cell_with_shape(objects, list.shape).map_err(|err| html_error("htmlTree", err))
    }
}

pub(in crate::builtins::strings::text_analytics) fn extract_html_text_value(
    value: Value,
    method: ExtractionMethod,
) -> BuiltinResult<Value> {
    match value {
        Value::Object(object) if object.is_class(HTML_TREE_CLASS) => {
            Ok(Value::string(extract_from_object(&object, method)?))
        }
        Value::Object(object) => Err(html_error(
            "extractHTMLText",
            format!(
                "extractHTMLText: expected HTML text or htmlTree, got object {}",
                object.class_name()
            ),
        )),
        Value::Cell(cell) if cell.data().iter().any(is_html_tree_value) => {
            extract_html_text_from_cell(cell, method)
        }
        other => {
            let list = text_items(other, "extractHTMLText")?;
            let shape = list.shape.clone();
            let mut texts = Vec::with_capacity(list.items.len());
            for item in list.items {
                match item {
                    Some(html) => {
                        let tree = parse_html_tree(&html)?;
                        texts.push(runmat_value::StringElement::text(tree.extract_text(method)));
                    }
                    None => texts.push(runmat_value::StringElement::Missing),
                }
            }
            string_output(texts, shape, "extractHTMLText")
        }
    }
}

fn extract_html_text_from_cell(cell: CellArray, method: ExtractionMethod) -> BuiltinResult<Value> {
    let shape = cell.shape().to_vec();
    let mut texts = Vec::with_capacity(cell.data().len());
    for value in cell.data() {
        match value {
            Value::String(text) if text.is_missing() => {
                texts.push(runmat_value::StringElement::Missing);
            }
            Value::StringArray(array)
                if array.data().len() == 1 && array.data()[0].is_missing() =>
            {
                texts.push(runmat_value::StringElement::Missing);
            }
            Value::Object(object) if object.is_class(HTML_TREE_CLASS) => {
                texts.push(runmat_value::StringElement::text(extract_from_object(
                    object, method,
                )?));
            }
            Value::Object(object) => {
                return Err(html_error(
                    "extractHTMLText",
                    format!(
                        "extractHTMLText: expected HTML text or htmlTree, got object {}",
                        object.class_name()
                    ),
                ));
            }
            other => {
                let html = scalar_text(other, "extractHTMLText")?;
                let tree = parse_html_tree(&html)?;
                texts.push(runmat_value::StringElement::text(tree.extract_text(method)));
            }
        }
    }
    string_output(texts, shape, "extractHTMLText")
}

fn is_html_tree_value(value: &Value) -> bool {
    matches!(value, Value::Object(object) if object.is_class(HTML_TREE_CLASS))
}

fn string_output(
    data: Vec<runmat_value::StringElement>,
    shape: Vec<usize>,
    fn_name: &str,
) -> BuiltinResult<Value> {
    if data.len() == 1 {
        Ok(Value::string(data.into_iter().next().unwrap_or_default()))
    } else {
        StringArray::from_elements_unbounded(data, shape)
            .map(Value::StringArray)
            .map_err(|err| html_error(fn_name, err))
    }
}

fn extract_from_object(object: &ObjectInstance, method: ExtractionMethod) -> BuiltinResult<String> {
    Ok(node_from_object(object, "extractHTMLText")?.extract_text(method))
}

fn find_element_value(
    runtime: Option<&crate::context::RuntimeContext>,
    value: Value,
    selector: &str,
) -> BuiltinResult<Value> {
    let selector = Selector::parse(selector)?;
    let mut matches = Vec::new();
    match value {
        Value::Object(object) if object.is_class(HTML_TREE_CLASS) => {
            let root = node_from_object(&object, "findElement")?;
            collect_selector_matches(&root, &selector, &mut matches)?;
        }
        Value::Cell(cell) => {
            for item in cell.data() {
                match item {
                    Value::Object(object) if object.is_class(HTML_TREE_CLASS) => {
                        let root = node_from_object(object, "findElement")?;
                        collect_selector_matches(&root, &selector, &mut matches)?;
                    }
                    other => {
                        return Err(html_error(
                            "findElement",
                            format!(
                                "findElement: expected htmlTree object, got {__vt_other}",
                                __vt_other = crate::value_text!(other)
                            ),
                        ));
                    }
                }
            }
        }
        Value::Object(object) => {
            return Err(html_error(
                "findElement",
                format!(
                    "findElement: expected htmlTree, got object {}",
                    object.class_name()
                ),
            ));
        }
        other => {
            return Err(html_error(
                "findElement",
                format!(
                    "findElement: expected htmlTree object, got {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            ));
        }
    }

    let objects = matches
        .into_iter()
        .map(|matched| matched.node.into_value(runtime, matched.parent.as_deref()))
        .collect::<BuiltinResult<Vec<_>>>()?;
    let rows = objects.len();
    Ok(Value::Cell(CellArray::new(objects, rows, 1).map_err(
        |err| html_error("findElement", format!("findElement: {err}")),
    )?))
}

fn get_attribute_value(value: Value, attr: &str) -> BuiltinResult<Value> {
    let attr = attr.trim().to_ascii_lowercase();
    if attr.is_empty() {
        return Err(html_error(
            "getAttribute",
            "getAttribute: attribute name must be nonempty",
        ));
    }
    match value {
        Value::Object(object) if object.is_class(HTML_TREE_CLASS) => {
            Ok(Value::string(attribute_from_object(&object, &attr)?))
        }
        Value::Object(object) => Err(html_error(
            "getAttribute",
            format!(
                "getAttribute: expected htmlTree, got object {}",
                object.class_name()
            ),
        )),
        Value::Cell(cell) => {
            let shape = cell.shape().to_vec();
            let mut values = Vec::with_capacity(cell.data().len());
            for item in cell.data() {
                match item {
                    Value::Object(object) if object.is_class(HTML_TREE_CLASS) => {
                        values.push(attribute_from_object(object, &attr)?);
                    }
                    other => {
                        return Err(html_error(
                            "getAttribute",
                            format!(
                                "getAttribute: expected htmlTree object, got {__vt_other}",
                                __vt_other = crate::value_text!(other)
                            ),
                        ));
                    }
                }
            }
            string_output(values, shape, "getAttribute")
        }
        other => Err(html_error(
            "getAttribute",
            format!(
                "getAttribute: expected htmlTree object, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn attribute_from_object(
    object: &ObjectInstance,
    attr: &str,
) -> BuiltinResult<runmat_value::StringElement> {
    let node = node_from_object(object, "getAttribute")?;
    match node {
        HtmlNode::Element(element) => Ok(element
            .attrs
            .get(attr)
            .cloned()
            .map(runmat_value::StringElement::text)
            .unwrap_or(runmat_value::StringElement::Missing)),
        HtmlNode::Text(_) => Ok(runmat_value::StringElement::Missing),
    }
}

fn node_from_object(object: &ObjectInstance, fn_name: &str) -> BuiltinResult<HtmlNode> {
    match object.properties().get("RawHTML") {
        Some(Value::String(html)) => parse_html_tree(html.as_str().ok_or_else(|| {
            html_error(fn_name, format!("{fn_name}: RawHTML must not be missing"))
        })?),
        Some(Value::CharArray(_)) | Some(Value::StringArray(_)) => {
            let html = scalar_text(
                object
                    .properties()
                    .get("RawHTML")
                    .expect("RawHTML checked above"),
                fn_name,
            )?;
            parse_html_tree(&html)
        }
        _ => Err(html_error(
            fn_name,
            format!("{fn_name}: invalid htmlTree object"),
        )),
    }
}

fn collect_selector_matches(
    root: &HtmlNode,
    selector: &Selector,
    out: &mut Vec<MatchedNode>,
) -> BuiltinResult<()> {
    let mut seen = BTreeSet::<Vec<usize>>::new();
    for chain in &selector.chains {
        for path in execute_selector_chain(root, chain)? {
            seen.insert(path);
        }
    }
    for path in seen {
        out.push(MatchedNode {
            node: node_at(root, &path)
                .ok_or_else(|| html_error("findElement", "findElement: invalid match"))?
                .clone(),
            parent: parent_name(root, &path).map(str::to_ascii_uppercase),
        });
    }
    Ok(())
}

fn execute_selector_chain(
    root: &HtmlNode,
    chain: &SelectorChain,
) -> BuiltinResult<Vec<Vec<usize>>> {
    let Some(first) = chain.parts.first() else {
        return Ok(Vec::new());
    };
    let mut candidates = all_paths(root)
        .into_iter()
        .filter(|path| matches_simple_selector(root, path, &first.simple))
        .collect::<Vec<_>>();

    for part in chain.parts.iter().skip(1) {
        let mut next = BTreeSet::<Vec<usize>>::new();
        for path in &candidates {
            match part.combinator.unwrap_or(Combinator::Descendant) {
                Combinator::Descendant => {
                    for descendant in descendant_paths(root, path) {
                        if matches_simple_selector(root, &descendant, &part.simple) {
                            next.insert(descendant);
                        }
                    }
                }
                Combinator::Child => {
                    for child in child_paths(root, path) {
                        if matches_simple_selector(root, &child, &part.simple) {
                            next.insert(child);
                        }
                    }
                }
                Combinator::AdjacentSibling => {
                    if let Some(sibling) = next_sibling_path(root, path) {
                        if matches_simple_selector(root, &sibling, &part.simple) {
                            next.insert(sibling);
                        }
                    }
                }
                Combinator::GeneralSibling => {
                    for sibling in following_sibling_paths(root, path) {
                        if matches_simple_selector(root, &sibling, &part.simple) {
                            next.insert(sibling);
                        }
                    }
                }
            }
        }
        candidates = next.into_iter().collect();
    }
    Ok(candidates)
}

fn all_paths(root: &HtmlNode) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    collect_paths(root, &mut Vec::new(), &mut out);
    out
}

fn collect_paths(node: &HtmlNode, path: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
    out.push(path.clone());
    if let HtmlNode::Element(element) = node {
        for (idx, child) in element.children.iter().enumerate() {
            path.push(idx);
            collect_paths(child, path, out);
            path.pop();
        }
    }
}

fn descendant_paths(root: &HtmlNode, path: &[usize]) -> Vec<Vec<usize>> {
    let Some(node) = node_at(root, path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut current = path.to_vec();
    if let HtmlNode::Element(element) = node {
        for (idx, child) in element.children.iter().enumerate() {
            current.push(idx);
            collect_paths(child, &mut current, &mut out);
            current.pop();
        }
    }
    out
}

fn child_paths(root: &HtmlNode, path: &[usize]) -> Vec<Vec<usize>> {
    match node_at(root, path) {
        Some(HtmlNode::Element(element)) => (0..element.children.len())
            .map(|idx| {
                let mut child = path.to_vec();
                child.push(idx);
                child
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn next_sibling_path(root: &HtmlNode, path: &[usize]) -> Option<Vec<usize>> {
    let (last, parent_path) = path.split_last()?;
    let parent = node_at(root, parent_path)?;
    let HtmlNode::Element(element) = parent else {
        return None;
    };
    let mut next = *last + 1;
    while next < element.children.len() {
        if matches!(element.children.get(next), Some(HtmlNode::Element(_))) {
            let mut sibling = parent_path.to_vec();
            sibling.push(next);
            return Some(sibling);
        }
        next += 1;
    }
    None
}

fn following_sibling_paths(root: &HtmlNode, path: &[usize]) -> Vec<Vec<usize>> {
    let Some((last, parent_path)) = path.split_last() else {
        return Vec::new();
    };
    let Some(HtmlNode::Element(parent)) = node_at(root, parent_path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for index in (*last + 1)..parent.children.len() {
        if matches!(parent.children.get(index), Some(HtmlNode::Element(_))) {
            let mut sibling = parent_path.to_vec();
            sibling.push(index);
            out.push(sibling);
        }
    }
    out
}

fn node_at<'a>(root: &'a HtmlNode, path: &[usize]) -> Option<&'a HtmlNode> {
    let mut node = root;
    for index in path {
        let HtmlNode::Element(element) = node else {
            return None;
        };
        node = element.children.get(*index)?;
    }
    Some(node)
}

fn matches_simple_selector(root: &HtmlNode, path: &[usize], selector: &SimpleSelector) -> bool {
    node_at(root, path)
        .map(|node| selector.matches(root, path, node))
        .unwrap_or(false)
}

fn parent_name<'a>(root: &'a HtmlNode, path: &[usize]) -> Option<&'a str> {
    let (_, parent_path) = path.split_last()?;
    match node_at(root, parent_path) {
        Some(HtmlNode::Element(element)) => Some(element.name.as_str()),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::builtins::strings::text_analytics) enum ExtractionMethod {
    Tree,
    Article,
    AllText,
}

impl ExtractionMethod {
    pub(in crate::builtins::strings::text_analytics) fn parse(value: &str) -> BuiltinResult<Self> {
        match value.to_ascii_lowercase().as_str() {
            "tree" => Ok(Self::Tree),
            "article" => Ok(Self::Article),
            "all-text" => Ok(Self::AllText),
            other => Err(html_error(
                "extractHTMLText",
                format!(
                    "extractHTMLText: ExtractionMethod must be 'tree', 'article', or 'all-text', got '{other}'"
                ),
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum HtmlNode {
    Element(HtmlElement),
    Text(String),
}

#[derive(Clone, Debug, PartialEq)]
struct HtmlElement {
    name: String,
    attrs: BTreeMap<String, String>,
    children: Vec<HtmlNode>,
    raw: String,
}

#[derive(Clone, Debug)]
struct Selector {
    chains: Vec<SelectorChain>,
}

#[derive(Clone, Debug)]
struct SelectorChain {
    parts: Vec<SelectorPart>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Combinator {
    Descendant,
    Child,
    AdjacentSibling,
    GeneralSibling,
}

#[derive(Clone, Debug)]
struct SelectorPart {
    combinator: Option<Combinator>,
    simple: SimpleSelector,
}

#[derive(Clone, Debug, Default)]
struct SimpleSelector {
    tag: Option<String>,
    id: Option<String>,
    classes: Vec<String>,
    attrs: Vec<AttrSelector>,
    empty: Option<bool>,
    first_child: Option<bool>,
    first_of_type: Option<bool>,
}

#[derive(Clone, Debug)]
struct AttrSelector {
    name: String,
    op: AttrSelectorOp,
    value: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttrSelectorOp {
    Exists,
    Exact,
    WhitespaceListContains,
    DashPrefix,
    Prefix,
    Suffix,
    Contains,
}

#[derive(Clone, Debug)]
struct MatchedNode {
    node: HtmlNode,
    parent: Option<String>,
}

impl Selector {
    fn parse(input: &str) -> BuiltinResult<Self> {
        let input = input.trim();
        if input.is_empty() {
            return Err(html_error(
                "findElement",
                "findElement: selector must be nonempty",
            ));
        }
        let mut chains = Vec::new();
        for group in split_selector_groups(input)? {
            let chain = SelectorChain::parse(group.trim())?;
            if !chain.parts.is_empty() {
                chains.push(chain);
            }
        }
        if chains.is_empty() {
            return Err(html_error(
                "findElement",
                "findElement: selector must contain at least one simple selector",
            ));
        }
        Ok(Self { chains })
    }
}

impl SelectorChain {
    fn parse(input: &str) -> BuiltinResult<Self> {
        let mut parts = Vec::new();
        let mut index = 0;
        let mut pending = None;

        while index < input.len() {
            let (after_space, had_space) = skip_selector_space(input, index);
            index = after_space;
            if index >= input.len() {
                break;
            }
            let ch = input[index..].chars().next().expect("in bounds");
            match ch {
                '>' | '+' | '~' => {
                    if parts.is_empty() {
                        return Err(html_error(
                            "findElement",
                            "findElement: selector cannot start with a combinator",
                        ));
                    }
                    if pending.is_some() {
                        return Err(html_error(
                            "findElement",
                            "findElement: selector cannot contain repeated combinators",
                        ));
                    }
                    pending = Some(match ch {
                        '>' => Combinator::Child,
                        '+' => Combinator::AdjacentSibling,
                        '~' => Combinator::GeneralSibling,
                        _ => unreachable!("matched selector combinator"),
                    });
                    index += ch.len_utf8();
                    continue;
                }
                _ => {}
            }
            if had_space && !parts.is_empty() && pending.is_none() {
                pending = Some(Combinator::Descendant);
            }

            let end = simple_selector_end(input, index)?;
            if end == index {
                return Err(html_error(
                    "findElement",
                    format!("findElement: invalid selector near '{}'", &input[index..]),
                ));
            }
            let simple = SimpleSelector::parse(&input[index..end])?;
            let combinator = if parts.is_empty() {
                if pending.is_some() {
                    return Err(html_error(
                        "findElement",
                        "findElement: selector cannot start with a combinator",
                    ));
                }
                None
            } else {
                pending.take().or(Some(Combinator::Descendant))
            };
            parts.push(SelectorPart { combinator, simple });
            index = end;
        }

        if pending.is_some() {
            return Err(html_error(
                "findElement",
                "findElement: selector cannot end with a combinator",
            ));
        }
        Ok(Self { parts })
    }
}

impl SimpleSelector {
    fn parse(input: &str) -> BuiltinResult<Self> {
        let mut selector = Self::default();
        let mut index = 0;

        if let Some(ch) = input.chars().next() {
            if ch == '*' {
                index += ch.len_utf8();
            } else if is_selector_ident_start(ch) {
                let end = consume_selector_ident(input, index);
                selector.tag = Some(input[index..end].to_ascii_lowercase());
                index = end;
            }
        }

        while index < input.len() {
            let ch = input[index..].chars().next().expect("in bounds");
            match ch {
                '.' => {
                    index += ch.len_utf8();
                    let end = consume_selector_ident(input, index);
                    if end == index {
                        return Err(html_error(
                            "findElement",
                            "findElement: class selector requires a name",
                        ));
                    }
                    selector.classes.push(input[index..end].to_string());
                    index = end;
                }
                '#' => {
                    index += ch.len_utf8();
                    let end = consume_selector_ident(input, index);
                    if end == index {
                        return Err(html_error(
                            "findElement",
                            "findElement: id selector requires a name",
                        ));
                    }
                    selector.id = Some(input[index..end].to_string());
                    index = end;
                }
                '[' => {
                    let Some(end) = matching_selector_bracket(input, index, '[', ']')? else {
                        return Err(html_error(
                            "findElement",
                            "findElement: attribute selector is missing ']'",
                        ));
                    };
                    selector
                        .attrs
                        .push(AttrSelector::parse(&input[index + 1..end])?);
                    index = end + 1;
                }
                ':' => {
                    let end = parse_pseudo_selector(input, index, &mut selector)?;
                    index = end;
                }
                _ => {
                    return Err(html_error(
                        "findElement",
                        format!("findElement: unsupported selector token '{ch}'"),
                    ));
                }
            }
        }

        Ok(selector)
    }

    fn matches(&self, root: &HtmlNode, path: &[usize], node: &HtmlNode) -> bool {
        let HtmlNode::Element(element) = node else {
            return false;
        };
        if let Some(tag) = &self.tag {
            if !element.name.eq_ignore_ascii_case(tag) {
                return false;
            }
        }
        if let Some(id) = &self.id {
            if element.attrs.get("id") != Some(id) {
                return false;
            }
        }
        if !self.classes.is_empty() {
            let classes = element
                .attrs
                .get("class")
                .map(|value| value.split_whitespace().collect::<Vec<_>>())
                .unwrap_or_default();
            if self
                .classes
                .iter()
                .any(|class| !classes.iter().any(|existing| existing == class))
            {
                return false;
            }
        }
        for attr in &self.attrs {
            let Some(value) = element.attrs.get(&attr.name) else {
                return false;
            };
            if let Some(expected) = &attr.value {
                if !attr.op.matches(value, expected) {
                    return false;
                }
            }
        }
        if let Some(expect_empty) = self.empty {
            let is_empty = element.children.iter().all(|child| match child {
                HtmlNode::Element(_) => false,
                HtmlNode::Text(text) => text.trim().is_empty(),
            });
            if is_empty != expect_empty {
                return false;
            }
        }
        if let Some(expect_first_child) = self.first_child {
            if is_first_element_child(root, path) != expect_first_child {
                return false;
            }
        }
        if let Some(expect_first_of_type) = self.first_of_type {
            if is_first_element_of_type(root, path, &element.name) != expect_first_of_type {
                return false;
            }
        }
        true
    }
}

impl AttrSelector {
    fn parse(input: &str) -> BuiltinResult<Self> {
        let input = input.trim();
        if input.is_empty() {
            return Err(html_error(
                "findElement",
                "findElement: attribute selector requires a name",
            ));
        }
        let Some((name, op, raw_value)) = split_attr_selector(input) else {
            return Ok(Self {
                name: input.to_ascii_lowercase(),
                op: AttrSelectorOp::Exists,
                value: None,
            });
        };
        let name = name.trim();
        if name.is_empty() {
            return Err(html_error(
                "findElement",
                "findElement: attribute selector requires a name",
            ));
        }
        let value = strip_selector_quotes(raw_value.trim())?;
        Ok(Self {
            name: name.to_ascii_lowercase(),
            op,
            value: Some(decode_html_entities(value)),
        })
    }
}

impl AttrSelectorOp {
    fn matches(self, actual: &str, expected: &str) -> bool {
        match self {
            Self::Exists => true,
            Self::Exact => actual == expected,
            Self::WhitespaceListContains => actual.split_whitespace().any(|part| part == expected),
            Self::DashPrefix => actual == expected || actual.starts_with(&format!("{expected}-")),
            Self::Prefix => actual.starts_with(expected),
            Self::Suffix => actual.ends_with(expected),
            Self::Contains => actual.contains(expected),
        }
    }
}

fn split_attr_selector(input: &str) -> Option<(&str, AttrSelectorOp, &str)> {
    let mut quote = None;
    for (idx, ch) in input.char_indices() {
        match (quote, ch) {
            (Some(active), current) if current == active => quote = None,
            (Some(_), _) => {}
            (None, '"' | '\'') => quote = Some(ch),
            (None, '=') => {
                let before = input[..idx].trim_end();
                let Some((op, name)) = before
                    .strip_suffix('~')
                    .map(|name| (AttrSelectorOp::WhitespaceListContains, name))
                    .or_else(|| {
                        before
                            .strip_suffix('|')
                            .map(|name| (AttrSelectorOp::DashPrefix, name))
                    })
                    .or_else(|| {
                        before
                            .strip_suffix('^')
                            .map(|name| (AttrSelectorOp::Prefix, name))
                    })
                    .or_else(|| {
                        before
                            .strip_suffix('$')
                            .map(|name| (AttrSelectorOp::Suffix, name))
                    })
                    .or_else(|| {
                        before
                            .strip_suffix('*')
                            .map(|name| (AttrSelectorOp::Contains, name))
                    })
                else {
                    return Some((before, AttrSelectorOp::Exact, &input[idx + ch.len_utf8()..]));
                };
                return Some((name, op, &input[idx + ch.len_utf8()..]));
            }
            _ => {}
        }
    }
    None
}

fn split_selector_groups(input: &str) -> BuiltinResult<Vec<&str>> {
    let mut groups = Vec::new();
    let mut start = 0;
    let mut quote = None;
    let mut bracket_depth = 0usize;
    let mut paren_depth = 0usize;
    for (idx, ch) in input.char_indices() {
        match (quote, ch) {
            (Some(active), current) if current == active => quote = None,
            (Some(_), _) => {}
            (None, '"' | '\'') => quote = Some(ch),
            (None, '[') => bracket_depth += 1,
            (None, ']') => bracket_depth = bracket_depth.saturating_sub(1),
            (None, '(') => paren_depth += 1,
            (None, ')') => paren_depth = paren_depth.saturating_sub(1),
            (None, ',') if bracket_depth == 0 && paren_depth == 0 => {
                groups.push(&input[start..idx]);
                start = idx + ch.len_utf8();
            }
            _ => {}
        }
    }
    groups.push(&input[start..]);
    if groups.iter().any(|group| group.trim().is_empty()) {
        return Err(html_error(
            "findElement",
            "findElement: selector group must be nonempty",
        ));
    }
    Ok(groups)
}

fn skip_selector_space(input: &str, mut index: usize) -> (usize, bool) {
    let mut skipped = false;
    while index < input.len() {
        let ch = input[index..].chars().next().expect("in bounds");
        if !ch.is_whitespace() {
            break;
        }
        skipped = true;
        index += ch.len_utf8();
    }
    (index, skipped)
}

fn simple_selector_end(input: &str, start: usize) -> BuiltinResult<usize> {
    let mut quote = None;
    let mut bracket_depth = 0usize;
    let mut paren_depth = 0usize;
    for (rel, ch) in input[start..].char_indices() {
        let idx = start + rel;
        match (quote, ch) {
            (Some(active), current) if current == active => quote = None,
            (Some(_), _) => {}
            (None, '"' | '\'') => quote = Some(ch),
            (None, '[') => bracket_depth += 1,
            (None, ']') => {
                bracket_depth = bracket_depth.checked_sub(1).ok_or_else(|| {
                    html_error("findElement", "findElement: unmatched ']' in selector")
                })?;
            }
            (None, '(') => paren_depth += 1,
            (None, ')') => {
                paren_depth = paren_depth.checked_sub(1).ok_or_else(|| {
                    html_error("findElement", "findElement: unmatched ')' in selector")
                })?;
            }
            (None, '>' | '+' | '~') if bracket_depth == 0 && paren_depth == 0 => return Ok(idx),
            (None, current)
                if current.is_whitespace() && bracket_depth == 0 && paren_depth == 0 =>
            {
                return Ok(idx);
            }
            _ => {}
        }
    }
    if quote.is_some() || bracket_depth != 0 || paren_depth != 0 {
        return Err(html_error(
            "findElement",
            "findElement: selector has unclosed quote, bracket, or parenthesis",
        ));
    }
    Ok(input.len())
}

fn matching_selector_bracket(
    input: &str,
    start: usize,
    open: char,
    close: char,
) -> BuiltinResult<Option<usize>> {
    let mut quote = None;
    let mut depth = 0usize;
    for (rel, ch) in input[start..].char_indices() {
        let idx = start + rel;
        match (quote, ch) {
            (Some(active), current) if current == active => quote = None,
            (Some(_), _) => {}
            (None, '"' | '\'') => quote = Some(ch),
            (None, current) if current == open => depth += 1,
            (None, current) if current == close => {
                depth = depth.checked_sub(1).ok_or_else(|| {
                    html_error("findElement", "findElement: unmatched selector delimiter")
                })?;
                if depth == 0 {
                    return Ok(Some(idx));
                }
            }
            _ => {}
        }
    }
    Ok(None)
}

fn parse_pseudo_selector(
    input: &str,
    start: usize,
    selector: &mut SimpleSelector,
) -> BuiltinResult<usize> {
    let name_start = start + 1;
    let name_end = consume_selector_ident(input, name_start);
    if name_end == name_start {
        return Err(html_error(
            "findElement",
            "findElement: pseudo-class selector requires a name",
        ));
    }
    let name = &input[name_start..name_end];
    if name.eq_ignore_ascii_case("empty") {
        selector.empty = Some(true);
        return Ok(name_end);
    }
    if name.eq_ignore_ascii_case("first-child") {
        selector.first_child = Some(true);
        return Ok(name_end);
    }
    if name.eq_ignore_ascii_case("first-of-type") {
        selector.first_of_type = Some(true);
        return Ok(name_end);
    }
    if name.eq_ignore_ascii_case("not") {
        if !input[name_end..].starts_with('(') {
            return Err(html_error(
                "findElement",
                "findElement: :not selector requires parentheses",
            ));
        }
        let Some(close) = matching_selector_bracket(input, name_end, '(', ')')? else {
            return Err(html_error(
                "findElement",
                "findElement: :not selector is missing ')'",
            ));
        };
        let inner = input[name_end + 1..close].trim();
        apply_negated_simple_pseudo(inner, selector)?;
        return Ok(close + 1);
    }
    Err(html_error(
        "findElement",
        format!("findElement: unsupported pseudo-class ':{name}'"),
    ))
}

fn apply_negated_simple_pseudo(input: &str, selector: &mut SimpleSelector) -> BuiltinResult<()> {
    let Some(name) = input.trim().strip_prefix(':') else {
        return Err(html_error(
            "findElement",
            "findElement: :not selector supports simple pseudo-classes only",
        ));
    };
    if name.eq_ignore_ascii_case("empty") {
        selector.empty = Some(false);
        return Ok(());
    }
    if name.eq_ignore_ascii_case("first-child") {
        selector.first_child = Some(false);
        return Ok(());
    }
    if name.eq_ignore_ascii_case("first-of-type") {
        selector.first_of_type = Some(false);
        return Ok(());
    }
    Err(html_error(
        "findElement",
        "findElement: :not selector supports :empty, :first-child, or :first-of-type",
    ))
}

fn is_first_element_child(root: &HtmlNode, path: &[usize]) -> bool {
    let Some((last, parent_path)) = path.split_last() else {
        return false;
    };
    let Some(HtmlNode::Element(parent)) = node_at(root, parent_path) else {
        return false;
    };
    parent
        .children
        .iter()
        .position(|child| matches!(child, HtmlNode::Element(_)))
        == Some(*last)
}

fn is_first_element_of_type(root: &HtmlNode, path: &[usize], name: &str) -> bool {
    let Some((last, parent_path)) = path.split_last() else {
        return false;
    };
    let Some(HtmlNode::Element(parent)) = node_at(root, parent_path) else {
        return false;
    };
    parent.children.iter().enumerate().find_map(|(idx, child)| {
        if matches!(child, HtmlNode::Element(element) if element.name.eq_ignore_ascii_case(name)) {
            Some(idx)
        } else {
            None
        }
    }) == Some(*last)
}

fn strip_selector_quotes(input: &str) -> BuiltinResult<&str> {
    let Some(first) = input.chars().next() else {
        return Ok(input);
    };
    if first != '"' && first != '\'' {
        return Ok(input);
    }
    let Some(last) = input.chars().last() else {
        return Ok(input);
    };
    if first != last || input.len() < first.len_utf8() + last.len_utf8() {
        return Err(html_error(
            "findElement",
            "findElement: attribute selector has an unterminated quoted value",
        ));
    }
    Ok(&input[first.len_utf8()..input.len() - last.len_utf8()])
}

fn consume_selector_ident(input: &str, start: usize) -> usize {
    let mut end = start;
    for (rel, ch) in input[start..].char_indices() {
        if rel == 0 {
            if !is_selector_ident_start(ch) {
                break;
            }
        } else if !is_selector_ident_continue(ch) {
            break;
        }
        end = start + rel + ch.len_utf8();
    }
    end
}

fn is_selector_ident_start(ch: char) -> bool {
    ch.is_ascii_alphabetic() || ch == '_' || ch == '-'
}

fn is_selector_ident_continue(ch: char) -> bool {
    is_selector_ident_start(ch) || ch.is_ascii_digit()
}

#[derive(Debug)]
struct OpenElement {
    name: String,
    attrs: BTreeMap<String, String>,
    children: Vec<HtmlNode>,
    start: usize,
}

fn parse_html_tree(html: &str) -> BuiltinResult<HtmlNode> {
    let mut stack = vec![OpenElement {
        name: "document".into(),
        attrs: BTreeMap::new(),
        children: Vec::new(),
        start: 0,
    }];
    let mut cursor = 0;

    while let Some(rel_start) = html[cursor..].find('<') {
        let tag_start = cursor + rel_start;
        push_text(&mut stack, &html[cursor..tag_start]);
        let Some(tag_end) = find_tag_end(html, tag_start) else {
            push_text(&mut stack, &html[tag_start..]);
            cursor = html.len();
            break;
        };
        let token = &html[tag_start + 1..tag_end];
        cursor = tag_end + 1;

        if token.starts_with("!--") {
            if let Some(close) = html[tag_start + 4..].find("-->") {
                cursor = tag_start + 4 + close + 3;
            }
            continue;
        }

        let trimmed = token.trim();
        if trimmed.is_empty() || trimmed.starts_with('!') || trimmed.starts_with('?') {
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix('/') {
            let name = tag_name(rest).to_ascii_lowercase();
            close_element(&mut stack, &name, html, cursor);
            continue;
        }

        let self_closing = trimmed.ends_with('/') || is_void_tag(tag_name(trimmed));
        let (name, attrs) = parse_open_tag(trimmed);
        if name.is_empty() {
            continue;
        }
        stack.push(OpenElement {
            name: name.to_ascii_lowercase(),
            attrs,
            children: Vec::new(),
            start: tag_start,
        });
        if self_closing {
            let lower = stack
                .last()
                .map(|open| open.name.clone())
                .unwrap_or_default();
            close_element(&mut stack, &lower, html, cursor);
        }
    }

    if cursor < html.len() {
        push_text(&mut stack, &html[cursor..]);
    }

    while stack.len() > 1 {
        close_top(&mut stack, html, html.len());
    }

    let root = stack.pop().expect("root element");
    let element_children = root
        .children
        .iter()
        .filter(|child| matches!(child, HtmlNode::Element(_)))
        .count();
    if element_children == 1 && root.children.iter().all(|child| !is_nonblank_text(child)) {
        Ok(root
            .children
            .into_iter()
            .find(|child| matches!(child, HtmlNode::Element(_)))
            .expect("one element child"))
    } else {
        let raw = html.to_string();
        Ok(HtmlNode::Element(HtmlElement {
            name: "html".into(),
            attrs: BTreeMap::new(),
            children: root.children,
            raw,
        }))
    }
}

fn push_text(stack: &mut [OpenElement], text: &str) {
    if !text.is_empty() {
        if let Some(current) = stack.last_mut() {
            current.children.push(HtmlNode::Text(text.to_string()));
        }
    }
}

fn find_tag_end(html: &str, tag_start: usize) -> Option<usize> {
    let mut quote: Option<char> = None;
    for (offset, ch) in html[tag_start + 1..].char_indices() {
        match (quote, ch) {
            (Some(active), current) if current == active => quote = None,
            (None, '"' | '\'') => quote = Some(ch),
            (None, '>') => return Some(tag_start + 1 + offset),
            _ => {}
        }
    }
    None
}

fn close_element(stack: &mut Vec<OpenElement>, name: &str, html: &str, end: usize) {
    let Some(pos) = stack.iter().rposition(|open| open.name == name) else {
        return;
    };
    while stack.len() > pos && stack.len() > 1 {
        close_top(stack, html, end);
    }
}

fn close_top(stack: &mut Vec<OpenElement>, html: &str, end: usize) {
    let Some(open) = stack.pop() else {
        return;
    };
    let safe_end = end.min(html.len()).max(open.start.min(html.len()));
    let raw = html[open.start.min(html.len())..safe_end].to_string();
    let node = HtmlNode::Element(HtmlElement {
        name: open.name,
        attrs: open.attrs,
        children: open.children,
        raw,
    });
    if let Some(parent) = stack.last_mut() {
        parent.children.push(node);
    }
}

fn tag_name(token: &str) -> &str {
    token
        .trim_start()
        .split(|ch: char| ch.is_whitespace() || ch == '/' || ch == '>')
        .next()
        .unwrap_or("")
}

fn parse_open_tag(token: &str) -> (String, BTreeMap<String, String>) {
    let mut rest = token.trim().trim_end_matches('/').trim();
    let name = tag_name(rest).to_string();
    rest = rest.get(name.len()..).unwrap_or("").trim();
    (name, parse_attrs(rest))
}

fn parse_attrs(mut rest: &str) -> BTreeMap<String, String> {
    let mut attrs = BTreeMap::new();
    while !rest.trim_start().is_empty() {
        rest = rest.trim_start();
        let name_end = rest
            .find(|ch: char| ch.is_whitespace() || ch == '=' || ch == '/')
            .unwrap_or(rest.len());
        if name_end == 0 {
            break;
        }
        let name = rest[..name_end].to_ascii_lowercase();
        rest = rest[name_end..].trim_start();
        let mut value = String::new();
        if let Some(after_eq) = rest.strip_prefix('=') {
            rest = after_eq.trim_start();
            if let Some(quote) = rest.chars().next().filter(|ch| *ch == '"' || *ch == '\'') {
                rest = &rest[quote.len_utf8()..];
                if let Some(end) = rest.find(quote) {
                    value = decode_html_entities(&rest[..end]);
                    rest = &rest[end + quote.len_utf8()..];
                } else {
                    value = decode_html_entities(rest);
                    rest = "";
                }
            } else {
                let value_end = rest
                    .find(|ch: char| ch.is_whitespace() || ch == '/')
                    .unwrap_or(rest.len());
                value = decode_html_entities(&rest[..value_end]);
                rest = &rest[value_end..];
            }
        }
        attrs.insert(name, value);
    }
    attrs
}

fn is_void_tag(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "area"
            | "base"
            | "br"
            | "col"
            | "embed"
            | "hr"
            | "img"
            | "input"
            | "link"
            | "meta"
            | "param"
            | "source"
            | "track"
            | "wbr"
    )
}

fn is_nonblank_text(node: &HtmlNode) -> bool {
    matches!(node, HtmlNode::Text(text) if !text.trim().is_empty())
}

impl HtmlNode {
    fn into_value(
        self,
        runtime: Option<&crate::context::RuntimeContext>,
        parent_name: Option<&str>,
    ) -> BuiltinResult<Value> {
        let (name, raw_html, text, attributes, children) = match self {
            HtmlNode::Text(text) => {
                let decoded = normalize_space(&decode_html_entities(&text));
                let attributes =
                    crate::execution::structure::construct_struct_from_fields_in_optional_context(
                        runtime,
                        std::iter::empty::<(&str, &Value)>(),
                    )?
                    .into_value_and_lease()
                    .0;
                (
                    Value::string("#text".to_string()),
                    Value::string(text),
                    Value::string(decoded),
                    attributes,
                    Value::Cell(
                        CellArray::new(Vec::new(), 0, 1)
                            .map_err(|err| html_error("htmlTree", format!("htmlTree: {err}")))?,
                    ),
                )
            }
            HtmlNode::Element(element) => {
                let name = element.name.to_ascii_uppercase();
                let text = HtmlNode::Element(element.clone()).extract_text(ExtractionMethod::Tree);
                let attribute_values = element
                    .attrs
                    .iter()
                    .map(|(key, value)| (key.as_str(), Value::string(value.clone())))
                    .collect::<Vec<_>>();
                let attributes =
                    crate::execution::structure::construct_struct_from_fields_in_optional_context(
                        runtime,
                        attribute_values.iter().map(|(key, value)| (*key, value)),
                    )?
                    .into_value_and_lease()
                    .0;
                let children = element
                    .children
                    .into_iter()
                    .map(|child| child.into_value(runtime, Some(&name)))
                    .collect::<BuiltinResult<Vec<_>>>()?;
                let child_count = children.len();
                (
                    Value::string(name),
                    Value::string(element.raw),
                    Value::string(text),
                    attributes,
                    Value::Cell(
                        CellArray::new(children, child_count, 1)
                            .map_err(|err| html_error("htmlTree", format!("htmlTree: {err}")))?,
                    ),
                )
            }
        };
        let parent = Value::String(
            parent_name
                .map(runmat_value::StringElement::text)
                .unwrap_or(runmat_value::StringElement::Missing),
        );
        let fields = [
            ("Name", name),
            ("RawHTML", raw_html),
            ("Text", text),
            ("Attributes", attributes),
            ("Children", children),
            ("Parent", parent),
        ];
        let object = crate::execution::object::construct_object_from_borrowed_fields(
            runtime,
            HTML_TREE_CLASS.display_name(),
            fields.iter().map(|(name, value)| (*name, value)),
        )?;
        Ok(object.into_value_and_lease().0)
    }

    fn extract_text(&self, method: ExtractionMethod) -> String {
        let body = find_body(self).unwrap_or(self);
        match method {
            ExtractionMethod::Tree | ExtractionMethod::Article => paragraph_text(body),
            ExtractionMethod::AllText => all_text(body),
        }
    }
}

fn find_body(node: &HtmlNode) -> Option<&HtmlNode> {
    match node {
        HtmlNode::Element(element) if element.name.eq_ignore_ascii_case("body") => Some(node),
        HtmlNode::Element(element) => element.children.iter().find_map(find_body),
        HtmlNode::Text(_) => None,
    }
}

fn paragraph_text(node: &HtmlNode) -> String {
    let mut blocks = Vec::new();
    collect_blocks(node, &mut blocks);
    if blocks.is_empty() {
        normalize_space(&all_text(node))
    } else {
        blocks.join("\n\n")
    }
}

fn collect_blocks(node: &HtmlNode, blocks: &mut Vec<String>) {
    match node {
        HtmlNode::Text(_) => {}
        HtmlNode::Element(element) => {
            if should_skip_text(&element.name) {
                return;
            }
            if is_block_tag(&element.name) {
                let inline = inline_text(element);
                if !inline.is_empty() {
                    blocks.push(inline);
                }
            }
            for child in &element.children {
                collect_blocks(child, blocks);
            }
        }
    }
}

fn inline_text(element: &HtmlElement) -> String {
    let mut text = String::new();
    for child in &element.children {
        match child {
            HtmlNode::Text(raw) => push_decoded_text(&mut text, raw),
            HtmlNode::Element(child_element) => {
                if should_skip_text(&child_element.name) || is_block_tag(&child_element.name) {
                    continue;
                }
                let nested = all_text(child);
                if !nested.is_empty() {
                    if !text.ends_with(char::is_whitespace) && !text.is_empty() {
                        text.push(' ');
                    }
                    text.push_str(&nested);
                }
            }
        }
    }
    normalize_space(&text)
}

fn all_text(node: &HtmlNode) -> String {
    let mut text = String::new();
    collect_all_text(node, &mut text);
    normalize_space(&text)
}

fn collect_all_text(node: &HtmlNode, out: &mut String) {
    match node {
        HtmlNode::Text(raw) => push_decoded_text(out, raw),
        HtmlNode::Element(element) => {
            if should_skip_text(&element.name) {
                return;
            }
            if element.name.eq_ignore_ascii_case("br") {
                out.push(' ');
                return;
            }
            for child in &element.children {
                collect_all_text(child, out);
                if matches!(child, HtmlNode::Element(child_element) if is_block_tag(&child_element.name))
                {
                    out.push(' ');
                }
            }
        }
    }
}

fn push_decoded_text(out: &mut String, raw: &str) {
    let decoded = decode_html_entities(raw);
    if !decoded.is_empty() {
        if !out.ends_with(char::is_whitespace) && !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&decoded);
    }
}

fn normalize_space(text: &str) -> String {
    let mut out = String::new();
    let mut in_space = false;
    for ch in text.chars() {
        if ch.is_whitespace() {
            in_space = true;
        } else {
            if in_space && !out.is_empty() {
                out.push(' ');
            }
            out.push(ch);
            in_space = false;
        }
    }
    out
}

fn should_skip_text(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "script" | "style" | "noscript" | "template" | "head"
    )
}

fn is_block_tag(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "address"
            | "article"
            | "aside"
            | "blockquote"
            | "body"
            | "dd"
            | "div"
            | "dl"
            | "dt"
            | "fieldset"
            | "figcaption"
            | "figure"
            | "footer"
            | "form"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
            | "header"
            | "hr"
            | "li"
            | "main"
            | "nav"
            | "ol"
            | "p"
            | "pre"
            | "section"
            | "table"
            | "tbody"
            | "td"
            | "tfoot"
            | "th"
            | "thead"
            | "tr"
            | "ul"
    )
}

fn decode_html_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        let after_amp = &rest[pos + 1..];
        let Some(semi) = after_amp.find(';') else {
            out.push('&');
            rest = after_amp;
            continue;
        };
        let entity = &after_amp[..semi];
        if let Some(decoded) = decode_entity(entity) {
            out.push(decoded);
        } else {
            out.push('&');
            out.push_str(entity);
            out.push(';');
        }
        rest = &after_amp[semi + 1..];
    }
    out.push_str(rest);
    out
}

fn decode_entity(entity: &str) -> Option<char> {
    match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        "nbsp" => Some(' '),
        "copy" => Some('\u{00A9}'),
        "reg" => Some('\u{00AE}'),
        "trade" => Some('\u{2122}'),
        value if value.starts_with("#x") || value.starts_with("#X") => {
            u32::from_str_radix(&value[2..], 16)
                .ok()
                .and_then(char::from_u32)
        }
        value if value.starts_with('#') => value[1..].parse::<u32>().ok().and_then(char::from_u32),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_builtins::BuiltinIntegerAuditKind;

    fn string_value(value: Value) -> String {
        match value {
            Value::String(text) => text.as_str().expect("nonmissing test text").to_owned(),
            other => panic!("expected string, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn extracts_text_from_scalar_html() {
        let html = Value::String(
            "<html><body><h1>THE SONNETS</h1><p>by William Shakespeare</p></body></html>"
                .to_string()
                .into(),
        );
        let out = futures::executor::block_on(extract_html_text_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![html]),
        ))
        .expect("extract");
        assert_eq!(string_value(out), "THE SONNETS\n\nby William Shakespeare");
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn extraction_preserves_string_array_shape() {
        let input = StringArray::new(
            vec![
                "<p>alpha</p>".to_string(),
                "<div>beta&nbsp;two</div>".to_string(),
            ],
            vec![1, 2],
        )
        .unwrap();
        let out = futures::executor::block_on(extract_html_text_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::StringArray(
                input,
            )]),
        ))
        .expect("extract");
        let Value::StringArray(array) = out else {
            panic!("expected string array");
        };
        assert_eq!(array.shape, vec![1, 2]);
        assert_eq!(array.data(), vec!["alpha", "beta two"]);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn all_text_skips_scripts_and_styles() {
        let html = Value::String(
            "<body><style>.x{}</style><p>visible</p><script>hidden()</script><span>tail</span></body>"
                .to_string().into(),
        );
        let out = futures::executor::block_on(extract_html_text_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                html,
                Value::String("ExtractionMethod".to_string().into()),
                Value::String("all-text".to_string().into()),
            ]),
        ))
        .expect("extract");
        assert_eq!(string_value(out), "visible tail");
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn quoted_attribute_gt_does_not_end_tag() {
        let html = Value::String("<p title=\"1 > 0\">ok &amp; done</p>".to_string().into());
        let out = futures::executor::block_on(extract_html_text_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![html]),
        ))
        .expect("extract");
        assert_eq!(string_value(out), "ok & done");
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn extraction_accepts_cell_array_of_text() {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        let cell = CellArray::new(
            vec![
                Value::String("<p>first</p>".to_string().into()),
                Value::String("<p>second</p>".to_string().into()),
            ],
            2,
            1,
        )
        .unwrap();
        let out = futures::executor::block_on(extract_html_text_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Cell(cell)]),
        ))
        .expect("extract");
        let Value::StringArray(array) = out else {
            panic!("expected string array");
        };
        assert_eq!(array.shape, vec![2, 1]);
        assert_eq!(array.data(), vec!["first", "second"]);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn html_tree_returns_object_with_core_properties() {
        let tree = futures::executor::block_on(html_tree_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
                "<html><body><p class='lead'>RunMat</p></body></html>"
                    .to_string()
                    .into(),
            )]),
        ))
        .expect("tree");
        let Value::Object(object) = tree else {
            panic!("expected object");
        };
        assert!(object.class_name().is(HTML_TREE_CLASS));
        assert_eq!(
            object.properties().get("Name"),
            Some(&Value::String("HTML".to_string().into()))
        );
        assert_eq!(
            object.properties().get("Text"),
            Some(&Value::String("RunMat".to_string().into()))
        );
        assert!(matches!(
            object.properties().get("Children"),
            Some(Value::Cell(_))
        ));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn html_tree_preserves_array_shape_as_cell_of_objects() {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        let input = StringArray::new(
            vec!["<p>one</p>".to_string(), "<p>two</p>".to_string()],
            vec![1, 2],
        )
        .unwrap();
        let out = futures::executor::block_on(html_tree_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::StringArray(
                input,
            )]),
        ))
        .expect("tree");
        let Value::Cell(cell) = out else {
            panic!("expected cell");
        };
        assert_eq!(cell.shape, vec![1, 2]);
        assert!(cell.data().iter().all(
            |value| matches!(value, Value::Object(object) if object.is_class(HTML_TREE_CLASS))
        ));
    }

    #[test]
    fn html_tree_rejects_numeric_and_resident_inputs_before_gather() {
        let numeric = futures::executor::block_on(html_tree_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(1.0)]),
        ))
        .expect_err("numeric input must reject");
        assert_eq!(numeric.identifier(), Some("RunMat:html:InvalidInput"));

        let resident = Value::GpuTensor(
            runmat_accelerate_api::test_support::TestAllocationOwner::new()
                .allocate_zeroed(
                    vec![1, 1],
                    runmat_accelerate_api::NumericElementType::F64,
                    runmat_accelerate_api::GpuTensorStorage::Real,
                )
                .expect("resident numeric admission fixture")
                .handle,
        );
        let resident = futures::executor::block_on(html_tree_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![resident]),
        ))
        .expect_err("resident input must reject before provider access");
        assert_eq!(resident.identifier(), Some("RunMat:html:InvalidInput"));
        assert_eq!(
            HTML_TREE_INTEGER_AUDIT.kind,
            BuiltinIntegerAuditKind::NotApplicable
        );
    }

    #[test]
    fn html_tree_truthfully_gates_runmat_cell_container_and_broad_cell_forms() {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let input = StringArray::new(
            vec!["<p>one</p>".to_string(), "<p>two</p>".to_string()],
            vec![1, 2],
        )
        .unwrap();
        let array = futures::executor::block_on(html_tree_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::StringArray(
                input,
            )]),
        ))
        .expect_err("cell object-array representation is gated");
        assert_eq!(
            array.identifier(),
            Some("RunMat:compatibility:HtmlTreeCellObjectArrayExtension")
        );

        let broad = Value::Cell(CellArray::new(vec![Value::from("<p>x</p>")], 1, 1).unwrap());
        let broad = futures::executor::block_on(html_tree_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![broad]),
        ))
        .expect_err("string-valued cell is gated");
        assert_eq!(
            broad.identifier(),
            Some("RunMat:compatibility:HtmlTreeBroadCellExtension")
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn extracts_from_html_tree_object() {
        let tree = futures::executor::block_on(html_tree_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
                "<article><h2>Title</h2><p>Body &amp; tail</p></article>"
                    .to_string()
                    .into(),
            )]),
        ))
        .expect("tree");
        let out = futures::executor::block_on(extract_html_text_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![tree]),
        ))
        .expect("extract");
        assert_eq!(string_value(out), "Title\n\nBody & tail");
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn find_element_supports_common_selectors_and_attribute_reads() {
        let tree = futures::executor::block_on(html_tree_builtin(None, crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "<div><a id='home' class='nav primary' href='/home'>Home</a><a class='nav'>Docs</a><p data-kind='lead'>Lead</p></div>"
                .to_string().into(),
        )])))
        .expect("tree");
        let links = futures::executor::block_on(find_element_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                tree.clone(),
                Value::String("a.nav".to_string().into()),
            ]),
        ))
        .expect("find links");
        let Value::Cell(link_cell) = links else {
            panic!("expected cell of htmlTree objects");
        };
        assert_eq!(link_cell.shape, vec![2, 1]);

        let link_text = futures::executor::block_on(extract_html_text_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Cell(
                link_cell.clone(),
            )]),
        ))
        .expect("extract link text");
        let Value::StringArray(link_text) = link_text else {
            panic!("expected string array");
        };
        assert_eq!(link_text.shape, vec![2, 1]);
        assert_eq!(link_text.data(), vec!["Home", "Docs"]);

        let hrefs = futures::executor::block_on(get_attribute_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Cell(link_cell),
                Value::String("href".to_string().into()),
            ]),
        ))
        .expect("hrefs");
        let Value::StringArray(hrefs) = hrefs else {
            panic!("expected string array");
        };
        assert_eq!(hrefs.shape, vec![2, 1]);
        assert_eq!(
            hrefs.data(),
            &[
                runmat_value::StringElement::text("/home"),
                runmat_value::StringElement::Missing
            ]
        );

        let lead = futures::executor::block_on(find_element_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                tree.clone(),
                Value::String("[data-kind=lead]".to_string().into()),
            ]),
        ))
        .expect("find attr");
        let Value::Cell(lead) = lead else {
            panic!("expected cell");
        };
        assert_eq!(lead.shape, vec![1, 1]);

        let home = futures::executor::block_on(find_element_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                tree,
                Value::String("#home".to_string().into()),
            ]),
        ))
        .expect("find id");
        let Value::Cell(home) = home else {
            panic!("expected cell");
        };
        assert_eq!(home.shape, vec![1, 1]);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn find_element_supports_combinators_empty_not_empty_and_groups() {
        let tree = futures::executor::block_on(html_tree_builtin(None, crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "<section><h1>Title</h1>\n<p class='lead'>Lead</p><label></label><label>Name</label></section>"
                .to_string().into(),
        )])))
        .expect("tree");
        let adjacent = futures::executor::block_on(find_element_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                tree.clone(),
                Value::String("h1 + p".to_string().into()),
            ]),
        ))
        .expect("adjacent");
        let Value::Cell(adjacent) = adjacent else {
            panic!("expected cell");
        };
        assert_eq!(adjacent.shape, vec![1, 1]);

        let child = futures::executor::block_on(find_element_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                tree.clone(),
                Value::String("section > p.lead".to_string().into()),
            ]),
        ))
        .expect("child");
        let Value::Cell(child) = child else {
            panic!("expected cell");
        };
        assert_eq!(child.shape, vec![1, 1]);

        let empty = futures::executor::block_on(find_element_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                tree.clone(),
                Value::String("label:empty".to_string().into()),
            ]),
        ))
        .expect("empty");
        let Value::Cell(empty) = empty else {
            panic!("expected cell");
        };
        assert_eq!(empty.shape, vec![1, 1]);

        let not_empty = futures::executor::block_on(find_element_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                tree,
                Value::String("label:not(:empty), h1".to_string().into()),
            ]),
        ))
        .expect("not empty");
        let Value::Cell(not_empty) = not_empty else {
            panic!("expected cell");
        };
        assert_eq!(not_empty.shape, vec![2, 1]);
        let text = futures::executor::block_on(extract_html_text_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Cell(not_empty)]),
        ))
        .expect("extract group order");
        let Value::StringArray(text) = text else {
            panic!("expected string array");
        };
        assert_eq!(text.data(), vec!["Title", "Name"]);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn get_attribute_returns_missing_for_absent_scalar_attribute() {
        let tree = futures::executor::block_on(html_tree_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
                "<a href='/home' data-literal='<missing>'>Home</a>"
                    .to_string()
                    .into(),
            )]),
        ))
        .expect("tree");
        let out = futures::executor::block_on(get_attribute_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                tree.clone(),
                Value::String("title".to_string().into()),
            ]),
        ))
        .expect("attribute");
        assert_eq!(out, Value::String(runmat_value::StringElement::Missing));
        let literal = futures::executor::block_on(get_attribute_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                tree,
                Value::string("data-literal"),
            ]),
        ))
        .expect("literal attribute");
        assert_eq!(literal, Value::String("<missing>".into()));
    }

    #[test]
    fn get_attribute_accepts_scalar_cell_character_attribute_name() {
        let tree = futures::executor::block_on(html_tree_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
                "<a href='/home'>Home</a>".to_string().into(),
            )]),
        ))
        .expect("tree");
        let attr = Value::Cell(
            CellArray::new(
                vec![Value::CharArray(runmat_value::CharArray::new_row("href"))],
                1,
                1,
            )
            .expect("scalar cell attribute"),
        );
        let out = futures::executor::block_on(get_attribute_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![tree, attr]),
        ))
        .expect("attribute");
        assert_eq!(string_value(out), "/home");
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn find_element_handles_quoted_attribute_selectors_and_empty_results() {
        let tree = futures::executor::block_on(html_tree_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
                "<div><p data-kind=\"lead item\">Lead</p></div>"
                    .to_string()
                    .into(),
            )]),
        ))
        .expect("tree");
        let quoted = futures::executor::block_on(find_element_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                tree.clone(),
                Value::String("p[data-kind=\"lead item\"]".to_string().into()),
            ]),
        ))
        .expect("quoted attribute selector");
        let Value::Cell(quoted) = quoted else {
            panic!("expected cell");
        };
        assert_eq!(quoted.shape, vec![1, 1]);

        let missing = futures::executor::block_on(find_element_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                tree,
                Value::String("span.unknown".to_string().into()),
            ]),
        ))
        .expect("empty result");
        let Value::Cell(missing) = missing else {
            panic!("expected cell");
        };
        assert_eq!(missing.shape, vec![0, 1]);
        assert!(missing.data().is_empty());
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn find_element_supports_css_attribute_operator_selectors() {
        let tree = futures::executor::block_on(html_tree_builtin(None, crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "<div><a href='manual.pdf' hreflang='en-US' rel='tag external' data-code='abc-123'>Manual</a><a href='guide.html' hreflang='en' rel='external' data-code='xyz'>Guide</a><a href='notes.txt' data-code='a$=b'>Notes</a></div>"
                .to_string().into(),
        )])))
        .expect("tree");

        for (selector, expected) in [
            ("a[href$='.pdf']", vec!["Manual"]),
            ("a[href^='guide']", vec!["Guide"]),
            ("a[rel~='tag']", vec!["Manual"]),
            ("a[hreflang|='en']", vec!["Manual", "Guide"]),
            ("a[data-code*='bc-']", vec!["Manual"]),
            ("a[data-code='a$=b']", vec!["Notes"]),
        ] {
            let matches = futures::executor::block_on(find_element_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![
                    tree.clone(),
                    Value::String(selector.to_string().into()),
                ]),
            ))
            .unwrap_or_else(|err| panic!("{selector} failed: {err}"));
            let text = futures::executor::block_on(extract_html_text_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![matches]),
            ))
            .unwrap_or_else(|err| panic!("{selector} text extraction failed: {err}"));
            match text {
                Value::String(text) => assert_eq!(vec![text], expected),
                Value::StringArray(array) => assert_eq!(array.data(), expected),
                other => panic!("expected extracted text for {selector}, got {other:?}"),
            }
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn find_element_supports_first_child_first_of_type_and_general_sibling() {
        let tree = futures::executor::block_on(html_tree_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "<section><p>Intro</p><span>Aside</span><a>First link</a><a>Second link</a></section>"
                .to_string()
                .into(),
        )]),
        ))
        .expect("tree");

        let first_child = futures::executor::block_on(find_element_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                tree.clone(),
                Value::String("p:first-child".to_string().into()),
            ]),
        ))
        .expect("first child");
        let text = futures::executor::block_on(extract_html_text_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![first_child]),
        ))
        .expect("first child text");
        assert_eq!(string_value(text), "Intro");

        let first_of_type = futures::executor::block_on(find_element_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                tree.clone(),
                Value::String("a:first-of-type".to_string().into()),
            ]),
        ))
        .expect("first of type");
        let text = futures::executor::block_on(extract_html_text_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![first_of_type]),
        ))
        .expect("first of type text");
        assert_eq!(string_value(text), "First link");

        let following_links = futures::executor::block_on(find_element_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                tree,
                Value::String("p ~ a".to_string().into()),
            ]),
        ))
        .expect("general sibling");
        let text = futures::executor::block_on(extract_html_text_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![following_links]),
        ))
        .expect("general sibling text");
        let Value::StringArray(text) = text else {
            panic!("expected string array");
        };
        assert_eq!(text.data(), vec!["First link", "Second link"]);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn find_element_rejects_unsupported_selectors() {
        let tree = futures::executor::block_on(html_tree_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
                "<p>x</p>".into(),
            )]),
        ))
        .expect("tree");
        let err = futures::executor::block_on(find_element_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                tree,
                Value::String("p:hover".to_string().into()),
            ]),
        ))
        .expect_err("unsupported selector");
        assert!(err.to_string().contains("unsupported pseudo-class"));

        let tree = futures::executor::block_on(html_tree_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
                "<p>x</p>".into(),
            )]),
        ))
        .expect("tree");
        let err = futures::executor::block_on(find_element_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                tree,
                Value::String("div > + p".to_string().into()),
            ]),
        ))
        .expect_err("repeated combinator");
        assert!(err.to_string().contains("repeated combinators"));
    }

    #[test]
    fn find_element_integer_audit_rejects_numeric_inputs_before_provider_access() {
        assert_eq!(
            FIND_ELEMENT_INTEGER_AUDIT.kind,
            BuiltinIntegerAuditKind::NotApplicable
        );
        for value in [
            Value::Int(runmat_value::IntValue::I8(1)),
            Value::Int(runmat_value::IntValue::I16(1)),
            Value::Int(runmat_value::IntValue::I32(1)),
            Value::Int(runmat_value::IntValue::I64(1)),
            Value::Int(runmat_value::IntValue::U8(1)),
            Value::Int(runmat_value::IntValue::U16(1)),
            Value::Int(runmat_value::IntValue::U32(1)),
            Value::Int(runmat_value::IntValue::U64(1)),
        ] {
            let error = futures::executor::block_on(find_element_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![
                    value,
                    Value::String("p".into()),
                ]),
            ))
            .expect_err("integer tree input");
            assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
        }
        let resident = Value::GpuTensor(
            runmat_accelerate_api::test_support::TestAllocationOwner::new()
                .allocate_zeroed(
                    vec![1, 1],
                    runmat_accelerate_api::NumericElementType::F64,
                    runmat_accelerate_api::GpuTensorStorage::Real,
                )
                .expect("resident numeric admission fixture")
                .handle,
        );
        let error = futures::executor::block_on(find_element_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                resident,
                Value::String("p".into()),
            ]),
        ))
        .expect_err("resident tree input");
        assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
    }

    #[test]
    fn get_attribute_integer_audit_rejects_all_numeric_roles_before_provider_access() {
        assert_eq!(
            GET_ATTRIBUTE_INTEGER_AUDIT.kind,
            BuiltinIntegerAuditKind::NotApplicable
        );
        for value in [
            Value::Int(runmat_value::IntValue::I8(1)),
            Value::Int(runmat_value::IntValue::I16(1)),
            Value::Int(runmat_value::IntValue::I32(1)),
            Value::Int(runmat_value::IntValue::I64(1)),
            Value::Int(runmat_value::IntValue::U8(1)),
            Value::Int(runmat_value::IntValue::U16(1)),
            Value::Int(runmat_value::IntValue::U32(1)),
            Value::Int(runmat_value::IntValue::U64(1)),
        ] {
            let error = futures::executor::block_on(get_attribute_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![
                    value.clone(),
                    Value::String("href".into()),
                ]),
            ))
            .expect_err("integer tree input");
            assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
            let tree = futures::executor::block_on(html_tree_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
                    "<a href='x'>x</a>".into(),
                )]),
            ))
            .expect("tree");
            let error = futures::executor::block_on(get_attribute_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![tree, value]),
            ))
            .expect_err("integer attribute input");
            assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
        }

        let resident = Value::GpuTensor(
            runmat_accelerate_api::test_support::TestAllocationOwner::new()
                .allocate_zeroed(
                    vec![1, 1],
                    runmat_accelerate_api::NumericElementType::F64,
                    runmat_accelerate_api::GpuTensorStorage::Real,
                )
                .expect("resident numeric admission fixture")
                .handle,
        );
        let error = futures::executor::block_on(get_attribute_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                resident,
                Value::String("href".into()),
            ]),
        ))
        .expect_err("resident tree input");
        assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
    }

    #[test]
    fn get_attribute_remains_scoped_to_html_tree_objects() {
        let object = ObjectInstance::new("OtherClass".to_string());
        let error = futures::executor::block_on(get_attribute_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::Object(object),
                Value::String("href".into()),
            ]),
        ))
        .expect_err("non-html object");
        assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn invalid_extraction_method_errors() {
        let err = futures::executor::block_on(extract_html_text_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::String("<p>x</p>".to_string().into()),
                Value::String("ExtractionMethod".to_string().into()),
                Value::String("summary".to_string().into()),
            ]),
        ))
        .expect_err("invalid method");
        assert!(err.to_string().contains("ExtractionMethod"));
    }

    #[test]
    fn extract_html_text_integer_audit_is_not_applicable() {
        assert_eq!(
            EXTRACT_HTML_INTEGER_AUDIT.kind,
            BuiltinIntegerAuditKind::NotApplicable
        );
        assert!(EXTRACT_HTML_INTEGER_AUDIT
            .notes
            .contains("All eight integer"));
    }

    #[test]
    fn extract_html_text_rejects_integer_and_resident_numeric_input_before_gather() {
        for value in [
            Value::Int(runmat_value::IntValue::I8(1)),
            Value::Int(runmat_value::IntValue::I16(1)),
            Value::Int(runmat_value::IntValue::I32(1)),
            Value::Int(runmat_value::IntValue::I64(1)),
            Value::Int(runmat_value::IntValue::U8(1)),
            Value::Int(runmat_value::IntValue::U16(1)),
            Value::Int(runmat_value::IntValue::U32(1)),
            Value::Int(runmat_value::IntValue::U64(1)),
        ] {
            let error = futures::executor::block_on(extract_html_text_builtin(
                None,
                crate::builtins::common::test_support::builtin_arguments(vec![value]),
            ))
            .expect_err("integer HTML input");
            assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
        }
        let resident = Value::GpuTensor(
            runmat_accelerate_api::test_support::TestAllocationOwner::new()
                .allocate_zeroed(
                    vec![1, 1],
                    runmat_accelerate_api::NumericElementType::F64,
                    runmat_accelerate_api::GpuTensorStorage::Real,
                )
                .expect("resident numeric admission fixture")
                .handle,
        );
        let error = futures::executor::block_on(extract_html_text_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![resident]),
        ))
        .expect_err("resident HTML input");
        assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
    }

    #[test]
    fn extract_html_text_strict_mode_gates_broad_text_containers() {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let matrix = Value::CharArray(
            runmat_value::CharArray::from_unicode_scalars(vec!['a', 'b', 'c', 'd'], 2, 2).unwrap(),
        );
        let error = futures::executor::block_on(extract_html_text_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![matrix]),
        ))
        .expect_err("strict char matrix gate");
        assert_eq!(
            error.identifier(),
            EXTRACT_HTML_CHAR_MATRIX_EXTENSION.error_identifier
        );
        let broad_cell =
            Value::Cell(CellArray::new(vec![Value::String("<p>x</p>".into())], 1, 1).unwrap());
        let error = futures::executor::block_on(extract_html_text_builtin(
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![broad_cell]),
        ))
        .expect_err("strict broad cell gate");
        assert_eq!(
            error.identifier(),
            EXTRACT_HTML_BROAD_CELL_EXTENSION.error_identifier
        );
    }
}
