//! `mtree`: a read-only set of parse-tree nodes over MATLAB source.
//!
//! The session's source-analysis port parses the text with RunMat's parser
//! and returns a flat preorder node table. An `mtree` value holds that table
//! and the selected node numbers; `mtree.subsref` answers every member and
//! index read on it.
use crate::builtins::common::path_state::PATH_LIST_SEPARATOR;
use crate::context::{ParseTreeNode, RuntimeContext};
use crate::execution::RootedValue;
use crate::object::indexing::{ObjectIndexKind, ObjectSubscript, ObjectSubscriptPath};
use crate::{BuiltinResult, RuntimeError};
use runmat_filesystem as fs;
use runmat_macros::runtime_builtin;
use runmat_types::{MemberAccess, StaticClassIdentity};
use runmat_value::{CharArray, ObjectInstance, Tensor, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub(crate) const MTREE_CLASS: StaticClassIdentity = StaticClassIdentity::new("mtree");
const SUBSREF: &str = "mtree.subsref";
static REGISTERED: crate::class_registry::ClassRegistration =
    crate::class_registry::ClassRegistration::new(MTREE_CLASS);

/// Node-table columns stored on every node set; the last one is the selection.
const KINDS: &str = "NodeKinds";
const STRINGS: &str = "NodeStrings";
const POSITIONS: &str = "NodePositions";
const LINES: &str = "NodeLines";
const LAST_LINES: &str = "NodeLastLines";
const PARENTS: &str = "NodeParents";
const SELECTED: &str = "SelectedNodes";
const FIELDS: [&str; 7] = [
    KINDS, STRINGS, POSITIONS, LINES, LAST_LINES, PARENTS, SELECTED,
];

fn error(identifier: &str, message: impl Into<String>) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin("mtree")
        .with_identifier(identifier)
        .build()
}
fn invalid(message: impl Into<String>) -> RuntimeError {
    error("RunMat:mtree:InvalidInput", message)
}

fn ensure_class_registered() {
    REGISTERED.ensure(|| {
        let properties = FIELDS
            .iter()
            .map(|&name| {
                (
                    name.into(),
                    crate::class_registry::RuntimeProperty {
                        display: None,
                        name: name.into(),
                        is_static: false,
                        is_constant: false,
                        is_dependent: false,
                        get_access: MemberAccess::Private,
                        set_access: MemberAccess::Private,
                        default_value: None,
                    },
                )
            })
            .collect::<HashMap<_, _>>();
        let mut methods = HashMap::new();
        methods.insert(
            crate::OBJECT_SUBSREF_METHOD.into(),
            crate::class_registry::RuntimeMethod {
                display: None,
                name: crate::OBJECT_SUBSREF_METHOD.into(),
                is_static: false,
                is_abstract: false,
                is_sealed: true,
                access: MemberAccess::Public,
                function_name: SUBSREF.into(),
                implicit_class_argument: None,
                role: runmat_types::ClassMethodRole::Ordinary,
            },
        );
        crate::class_registry::register_builtin_class(
            MTREE_CLASS,
            crate::class_registry::RuntimeClass {
                display: None,
                events: Default::default(),
                name: MTREE_CLASS.into(),
                parent: None,
                properties,
                methods,
            },
        );
    });
}

/// The decoded node table and the selected 0-based node indices.
struct NodeSet {
    kinds: Vec<String>,
    strings: Vec<String>,
    positions: Vec<f64>,
    lines: Vec<f64>,
    last_lines: Vec<f64>,
    parents: Vec<f64>,
    selected: Vec<usize>,
}

fn column(values: Vec<f64>) -> BuiltinResult<Value> {
    let rows = values.len();
    Tensor::new(values, vec![rows, 1])
        .map(Value::Tensor)
        .map_err(|source| invalid(format!("mtree: {source}")))
}
fn text_column(values: &[String]) -> BuiltinResult<Value> {
    let cells = values
        .iter()
        .map(|text| Value::CharArray(CharArray::new_row(text)))
        .collect();
    crate::make_cell(cells, values.len(), 1).map_err(|source| invalid(format!("mtree: {source}")))
}

fn text_of(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => text.as_str().map(str::to_owned),
        Value::StringArray(array) if array.data().len() == 1 => {
            array.data()[0].as_str().map(str::to_owned)
        }
        Value::CharArray(chars) if chars.rows <= 1 => {
            runmat_value::decode_utf16_code_units(chars.data()).ok()
        }
        _ => None,
    }
}

/// Source text from a character vector, character matrix (rows joined with
/// newlines) or string scalar.
fn source_text(value: &Value) -> BuiltinResult<String> {
    if let Value::CharArray(chars) = value {
        if chars.rows > 1 {
            let mut lines = Vec::with_capacity(chars.rows);
            for row in 0..chars.rows {
                let units = (0..chars.cols)
                    .map(|col| chars.data()[row + col * chars.rows])
                    .collect::<Vec<_>>();
                lines.push(
                    runmat_value::decode_utf16_code_units(&units)
                        .map_err(|source| invalid(format!("mtree: {source}")))?,
                );
            }
            return Ok(lines.join("\n"));
        }
    }
    text_of(value).ok_or_else(|| {
        invalid("mtree: source must be a character vector, character matrix or string scalar")
    })
}

impl NodeSet {
    fn from_nodes(nodes: Vec<ParseTreeNode>) -> Self {
        let selected = (0..nodes.len()).collect();
        let mut set = NodeSet {
            kinds: Vec::with_capacity(nodes.len()),
            strings: Vec::with_capacity(nodes.len()),
            positions: Vec::with_capacity(nodes.len()),
            lines: Vec::with_capacity(nodes.len()),
            last_lines: Vec::with_capacity(nodes.len()),
            parents: Vec::with_capacity(nodes.len()),
            selected,
        };
        for node in nodes {
            set.kinds.push(node.kind);
            set.strings.push(node.text);
            set.positions.push(node.position as f64);
            set.lines.push(node.line as f64);
            set.last_lines.push(node.last_line as f64);
            set.parents
                .push(node.parent.map_or(0.0, |parent| (parent + 1) as f64));
        }
        set
    }

    fn decode(object: &ObjectInstance) -> BuiltinResult<Self> {
        let field = |name: &str| {
            object
                .property(name)
                .ok_or_else(|| invalid(format!("{SUBSREF}: receiver is missing {name}")))
        };
        let numbers = |name: &str| -> BuiltinResult<Vec<f64>> {
            match field(name)? {
                Value::Tensor(tensor) => Ok(tensor.materialize_f64()),
                Value::Num(value) => Ok(vec![*value]),
                _ => Err(invalid(format!("{SUBSREF}: {name} is not numeric"))),
            }
        };
        let texts = |name: &str| -> BuiltinResult<Vec<String>> {
            match field(name)? {
                Value::Cell(cell) => cell
                    .data()
                    .iter()
                    .map(|value| {
                        text_of(value)
                            .ok_or_else(|| invalid(format!("{SUBSREF}: {name} holds non-text")))
                    })
                    .collect(),
                _ => Err(invalid(format!("{SUBSREF}: {name} is not a cell array"))),
            }
        };
        let set = NodeSet {
            kinds: texts(KINDS)?,
            strings: texts(STRINGS)?,
            positions: numbers(POSITIONS)?,
            lines: numbers(LINES)?,
            last_lines: numbers(LAST_LINES)?,
            parents: numbers(PARENTS)?,
            selected: numbers(SELECTED)?
                .into_iter()
                .map(|index| index as usize - 1)
                .collect(),
        };
        let total = set.kinds.len();
        if [
            set.strings.len(),
            set.positions.len(),
            set.lines.len(),
            set.last_lines.len(),
            set.parents.len(),
        ]
        .iter()
        .any(|&len| len != total)
            || set.selected.iter().any(|&index| index >= total)
        {
            return Err(invalid(format!(
                "{SUBSREF}: receiver node table is inconsistent"
            )));
        }
        Ok(set)
    }

    fn with_selection(&self, selected: Vec<usize>) -> Self {
        NodeSet {
            kinds: self.kinds.clone(),
            strings: self.strings.clone(),
            positions: self.positions.clone(),
            lines: self.lines.clone(),
            last_lines: self.last_lines.clone(),
            parents: self.parents.clone(),
            selected,
        }
    }

    fn publish(&self, runtime: Option<&RuntimeContext>) -> BuiltinResult<RootedValue> {
        ensure_class_registered();
        let fields = [
            (KINDS, text_column(&self.kinds)?),
            (STRINGS, text_column(&self.strings)?),
            (POSITIONS, column(self.positions.clone())?),
            (LINES, column(self.lines.clone())?),
            (LAST_LINES, column(self.last_lines.clone())?),
            (PARENTS, column(self.parents.clone())?),
            (
                SELECTED,
                column(
                    self.selected
                        .iter()
                        .map(|&index| (index + 1) as f64)
                        .collect(),
                )?,
            ),
        ];
        crate::execution::object::construct_object_from_borrowed_fields(
            runtime,
            MTREE_CLASS.display_name(),
            fields.iter().map(|(name, value)| (*name, value)),
        )
    }

    fn selected_numbers(&self, values: &[f64]) -> BuiltinResult<Value> {
        column(self.selected.iter().map(|&index| values[index]).collect())
    }

    fn selected_texts(&self, values: &[String]) -> BuiltinResult<Value> {
        let texts = self
            .selected
            .iter()
            .map(|&index| values[index].clone())
            .collect::<Vec<_>>();
        text_column(&texts)
    }

    /// Read-only members. `kind` gives the first selected node's kind, or an
    /// empty character vector for an empty set.
    fn property(&self, name: &str) -> Option<BuiltinResult<Value>> {
        Some(match name {
            "count" => Ok(Value::Num(self.selected.len() as f64)),
            "indices" => column(
                self.selected
                    .iter()
                    .map(|&index| (index + 1) as f64)
                    .collect(),
            ),
            "kinds" => self.selected_texts(&self.kinds),
            "strings" => self.selected_texts(&self.strings),
            "kind" => Ok(Value::CharArray(CharArray::new_row(
                self.selected
                    .first()
                    .map_or("", |&index| self.kinds[index].as_str()),
            ))),
            "lineno" => self.selected_numbers(&self.lines),
            "lastone" => self.selected_numbers(&self.last_lines),
            "position" => self.selected_numbers(&self.positions),
            _ => return None,
        })
    }

    /// `mtfind('Kind', K)`: the selected nodes whose kind is K, or one of the
    /// kinds in a cell array K.
    fn mtfind(&self, args: &[Value]) -> BuiltinResult<NodeSet> {
        if args.is_empty() || !args.len().is_multiple_of(2) {
            return Err(invalid("mtfind: expected criterion name and value pairs"));
        }
        let mut selected = self.selected.clone();
        for pair in args.chunks(2) {
            let criterion =
                text_of(&pair[0]).ok_or_else(|| invalid("mtfind: criterion name must be text"))?;
            if !criterion.eq_ignore_ascii_case("Kind") {
                return Err(invalid(format!(
                    "mtfind: unsupported criterion '{criterion}'; RunMat supports 'Kind'"
                )));
            }
            let wanted = match &pair[1] {
                Value::Cell(cell) => cell
                    .data()
                    .iter()
                    .map(|value| {
                        text_of(value).ok_or_else(|| invalid("mtfind: kinds must be text"))
                    })
                    .collect::<BuiltinResult<Vec<_>>>()?,
                value => vec![text_of(value).ok_or_else(|| invalid("mtfind: kind must be text"))?],
            };
            selected.retain(|&index| wanted.iter().any(|kind| *kind == self.kinds[index]));
        }
        Ok(self.with_selection(selected))
    }

    /// `select(i)`: the set holding node number i of the whole tree.
    fn select(&self, args: &[Value]) -> BuiltinResult<NodeSet> {
        let numbers = match args {
            [value] => index_numbers(value)?,
            _ => return Err(invalid("select: expected one node number")),
        };
        let total = self.kinds.len();
        let selected = numbers
            .into_iter()
            .map(|number| {
                if number >= 1 && number <= total {
                    Ok(number - 1)
                } else {
                    Err(error(
                        "RunMat:mtree:NodeOutOfRange",
                        format!("select: node {number} is outside 1..{total}"),
                    ))
                }
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        Ok(self.with_selection(selected))
    }

    /// `T(k)`: positions within the current set, a logical mask over it, or `:`.
    fn index(&self, args: &[Value]) -> BuiltinResult<NodeSet> {
        let [selector] = args else {
            return Err(invalid("mtree: index a node set with one subscript"));
        };
        let count = self.selected.len();
        let positions = match selector {
            Value::CharArray(chars)
                if chars.rows == 1
                    && chars.cols == 1
                    && chars.data()[0]
                        == runmat_value::Utf16CodeUnit::from_raw(u16::from(b':')) =>
            {
                (0..count).collect()
            }
            Value::Bool(flag) => {
                if count != 1 {
                    return Err(invalid("mtree: logical index must match the node count"));
                }
                if *flag {
                    vec![0]
                } else {
                    vec![]
                }
            }
            Value::LogicalArray(mask) => {
                if mask.data.len() != count {
                    return Err(invalid("mtree: logical index must match the node count"));
                }
                (0..count).filter(|&i| mask.data[i] != 0).collect()
            }
            value => index_numbers(value)?
                .into_iter()
                .map(|number| {
                    if number >= 1 && number <= count {
                        Ok(number - 1)
                    } else {
                        Err(error(
                            "RunMat:mtree:NodeOutOfRange",
                            format!("mtree: index {number} exceeds the {count} selected nodes"),
                        ))
                    }
                })
                .collect::<BuiltinResult<Vec<_>>>()?,
        };
        Ok(self.with_selection(positions.into_iter().map(|i| self.selected[i]).collect()))
    }
}

fn index_numbers(value: &Value) -> BuiltinResult<Vec<usize>> {
    let values = match value {
        Value::Num(number) => vec![*number],
        Value::Int(number) => vec![number.to_f64()],
        Value::Tensor(tensor) => tensor.materialize_f64(),
        _ => return Err(invalid("mtree: node numbers must be positive integers")),
    };
    values
        .into_iter()
        .map(|number| {
            if number.fract() == 0.0 && number >= 1.0 {
                Ok(number as usize)
            } else {
                Err(invalid("mtree: node numbers must be positive integers"))
            }
        })
        .collect()
}

/// `mtree(file,'-file')` reads through the selected filesystem. A relative
/// name not found in the current folder is looked up on the search path.
async fn read_source_file(runtime: &RuntimeContext, name: &str) -> BuiltinResult<String> {
    let mut candidates = vec![PathBuf::from(name)];
    if !Path::new(name).is_absolute() {
        if let Some(search) = runtime.search_path() {
            candidates.extend(
                search
                    .current_string()
                    .split(PATH_LIST_SEPARATOR)
                    .filter(|entry| !entry.is_empty())
                    .map(|entry| Path::new(entry).join(name)),
            );
        }
    }
    for candidate in &candidates {
        if let Ok(bytes) = fs::read_async(candidate).await {
            return String::from_utf8(bytes).map_err(|_| {
                invalid(format!(
                    "mtree: '{}' is not UTF-8 text",
                    candidate.display()
                ))
            });
        }
    }
    Err(error(
        "RunMat:mtree:FileNotFound",
        format!("mtree: cannot open file '{name}'"),
    ))
}

#[runtime_builtin(
    name = "mtree",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::diagnostics::mtree"
)]
async fn mtree_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.ok_or_else(|| invalid("mtree: runtime context is required"))?;
    let source = args
        .first()
        .ok_or_else(|| invalid("mtree: not enough input arguments"))?;
    let mut from_file = false;
    if !runmat_builtins::MTREE_DESCRIPTOR.accepts_input_count(args.len()) {
        return Err(invalid(
            "mtree: expected source and an optional '-file' flag",
        ));
    }
    if let Some(flag) = args.get(1) {
        match text_of(flag).as_deref() {
            Some("-file") => from_file = true,
            Some(other) => {
                return Err(invalid(format!("mtree: unsupported option '{other}'")));
            }
            None => return Err(invalid("mtree: options must be text")),
        }
    }
    let text = if from_file {
        let name = text_of(source)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| {
                invalid("mtree: file name must be a character vector or string scalar")
            })?;
        read_source_file(&runtime, &name).await?
    } else {
        source_text(source)?
    };
    let analyzer = runtime
        .service_ports()
        .source_analyzer()
        .cloned()
        .ok_or_else(|| {
            error(
                "RunMat:mtree:ParserUnavailable",
                "mtree: this host does not provide a source parser",
            )
        })?;
    let nodes = analyzer.parse_tree(runtime.clone(), text).await?;
    NodeSet::from_nodes(nodes).publish(Some(&runtime))
}

fn paren_args(step: &ObjectSubscript) -> BuiltinResult<Vec<Value>> {
    match step.selector_value()? {
        Value::Cell(cell) => Ok(cell.data().to_vec()),
        other => Ok(vec![other]),
    }
}

#[runtime_builtin(
    name = "mtree.subsref",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::diagnostics::mtree"
)]
async fn mtree_subsref(
    runtime: Option<RuntimeContext>,
    receiver: Value,
    subscript: Value,
) -> BuiltinResult<RootedValue> {
    let Value::Object(object) = &receiver else {
        return Err(invalid(format!("{SUBSREF}: receiver must be an mtree")));
    };
    if !object.is_class(MTREE_CLASS) {
        return Err(invalid(format!("{SUBSREF}: receiver must be an mtree")));
    }
    let set = NodeSet::decode(object)?;
    let path = crate::object::indexing::parse_standard_substruct(&subscript)?;
    let steps = path.steps();
    let first = steps
        .first()
        .ok_or_else(|| invalid(format!("{SUBSREF}: empty subscript")))?;
    let (value, consumed) = match first.kind() {
        ObjectIndexKind::Member => {
            let name = text_of(&first.selector_value()?)
                .ok_or_else(|| invalid(format!("{SUBSREF}: member name must be text")))?;
            let call = steps
                .get(1)
                .filter(|step| step.kind() == ObjectIndexKind::Paren)
                .map(paren_args)
                .transpose()?;
            let consumed = if call.is_some() { 2 } else { 1 };
            let args = call.unwrap_or_default();
            match name.as_str() {
                "mtfind" => (set.mtfind(&args)?.publish(runtime.as_ref())?, consumed),
                "select" => (set.select(&args)?.publish(runtime.as_ref())?, consumed),
                _ => match set.property(&name) {
                    Some(value) => {
                        let value = RootedValue::in_optional_context(value?, runtime.as_ref())?;
                        (value, 1)
                    }
                    None => {
                        return Err(error(
                            "MATLAB:noSuchMethodOrField",
                            format!(
                            "Unrecognized method, property, or field '{name}' for class 'mtree'."
                        ),
                        ))
                    }
                },
            }
        }
        ObjectIndexKind::Paren => (
            set.index(&paren_args(first)?)?.publish(runtime.as_ref())?,
            1,
        ),
        ObjectIndexKind::Brace => {
            return Err(invalid(
                "mtree: brace indexing is not supported for mtree values",
            ))
        }
    };
    if consumed == steps.len() {
        return Ok(value);
    }
    let mut remaining = path.into_steps_in_context(runtime.as_ref())?.into_iter();
    for _ in 0..consumed {
        remaining.next();
    }
    let suffix = ObjectSubscriptPath::from_remaining_in_context(runtime.as_ref(), remaining)?;
    match runtime.as_ref() {
        Some(runtime) => {
            crate::object::protocol::read_subscript_path_in_context(
                runtime,
                value.value().clone(),
                suffix,
                None,
            )
            .await
        }
        None => {
            crate::object::protocol::read_subscript_path(value.value().clone(), suffix, None).await
        }
    }
}
