//! Argument projection for a language call that has resolved to buildtool.
//!
//! Parsing a command establishes its words, not that the identifier denotes the
//! tool. Hosts must use normal name resolution and selected project authority.

use std::fmt;

use crate::{Expr, Span};

#[derive(Clone, Debug, PartialEq)]
pub struct BuildToolCommand {
    pub build_file: Option<String>,
    pub action: BuildToolAction,
    /// Arguments written after each requested task name, index-aligned with
    /// the requested names. Empty when no task name carries arguments.
    pub task_arguments: Vec<Vec<BuildToolTaskArgument>>,
    pub options: BuildToolOptions,
}

impl BuildToolCommand {
    pub fn new(build_file: Option<String>, action: BuildToolAction) -> Self {
        Self {
            build_file,
            action,
            task_arguments: Vec::new(),
            options: BuildToolOptions::default(),
        }
    }
}

/// Run options that change reporting or scheduling, not task selection.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BuildToolOptions {
    /// `-verbosity level`; `None` keeps the default (`Concise`).
    pub verbosity: Option<BuildVerbosity>,
    /// `-parallel`: run independent tasks in the current process pool.
    pub parallel: bool,
    /// `-ui`: show `TestTask` results in the Test Browser.
    pub ui: bool,
}

pub use runmat_types::verbosity::Verbosity as BuildVerbosity;

/// One literal task argument written in command syntax. `Name=Value`
/// contributes the name as text followed by the value.
#[derive(Clone, Debug, PartialEq)]
pub enum BuildToolTaskArgument {
    /// A double-quoted string scalar.
    String(String),
    /// A single-quoted character vector.
    Char(String),
    Number(f64),
    Logical(bool),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BuildToolAction {
    /// List task names and descriptions without invoking them.
    List,
    /// `-tasks all`: also list the members of task groups.
    ListAll,
    /// Run the named tasks, or the authored defaults if empty.
    Run(Vec<String>),
    /// Select tasks normally, but do not execute explicitly skipped actions.
    RunWithSkip {
        task_names: Vec<String>,
        skip: Vec<String>,
    },
    /// Run independent tasks after a task failure, retaining failed status.
    RunContinuing {
        task_names: Vec<String>,
        skip: Vec<String>,
    },
    /// `-init`: create a starter `buildfile.m` in the current folder.
    Init,
}

impl BuildToolAction {
    pub fn run(task_names: Vec<String>, skip: Vec<String>) -> Self {
        if skip.is_empty() {
            Self::Run(task_names)
        } else {
            Self::RunWithSkip { task_names, skip }
        }
    }

    pub fn run_with_failure_policy(
        task_names: Vec<String>,
        skip: Vec<String>,
        continue_on_failure: bool,
    ) -> Self {
        if continue_on_failure {
            Self::RunContinuing { task_names, skip }
        } else {
            Self::run(task_names, skip)
        }
    }

    pub fn is_run(&self) -> bool {
        !matches!(self, Self::List | Self::ListAll | Self::Init)
    }

    pub fn task_names(&self) -> &[String] {
        match self {
            Self::Run(task_names)
            | Self::RunWithSkip { task_names, .. }
            | Self::RunContinuing { task_names, .. } => task_names,
            Self::List | Self::ListAll | Self::Init => &[],
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BuildToolArgumentError {
    pub span: Span,
    pub message: String,
}

impl fmt::Display for BuildToolArgumentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for BuildToolArgumentError {}

/// Project exactly the command operands emitted by the source parser. Empty
/// input describes the default action after a host resolves a bare name.
/// Function-call expressions and nonliteral operands do not enter this path.
pub fn parse_build_tool_arguments(
    args: &[Expr],
) -> Result<BuildToolCommand, BuildToolArgumentError> {
    parse_words(
        args.iter()
            .map(|arg| command_word(arg).map(|word| (word, arg.span()))),
    )
}

/// Consume recorded command words without reparsing the source.
pub fn parse_build_tool_words(
    words: impl IntoIterator<Item = String>,
    span: Span,
) -> Result<BuildToolCommand, BuildToolArgumentError> {
    parse_words(words.into_iter().map(|word| Ok((word, span))))
}

fn parse_words(
    args: impl IntoIterator<Item = Result<(String, Span), BuildToolArgumentError>>,
) -> Result<BuildToolCommand, BuildToolArgumentError> {
    let mut build_file = None;
    let mut listing = false;
    let mut listed_all = false;
    let mut continue_on_failure = false;
    let mut init = None;
    let mut option_span = None;
    let mut options = BuildToolOptions::default();
    let mut task_arguments = Vec::new();
    let mut requested = Vec::new();
    let mut skip = Vec::new();
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let (word, span) = arg?;
        validate_word(&word, span)?;
        match word.as_str() {
            "-buildFile" => {
                if build_file.is_some() {
                    return Err(argument_error(span, "specify -buildFile only once"));
                }
                let (path, path_span) = args
                    .next()
                    .ok_or_else(|| argument_error(span, "-buildFile needs a path"))??;
                validate_word(&path, path_span)?;
                if path.starts_with('-') {
                    return Err(argument_error(
                        path_span,
                        "-buildFile needs a path; use ./ for a path starting with '-'",
                    ));
                }
                build_file = Some(path);
            }
            "-skip" if !listing => {
                let (name, task_span) = args
                    .next()
                    .ok_or_else(|| argument_error(span, "-skip needs a task name"))??;
                validate_word(&name, task_span)?;
                if name.starts_with('-') {
                    return Err(argument_error(task_span, "-skip needs a task name"));
                }
                skip.push(name);
            }
            "-skip" => return Err(argument_error(span, "-tasks cannot be combined with -skip")),
            "-continueOnFailure" if listing => {
                return Err(argument_error(
                    span,
                    "-tasks cannot be combined with -continueOnFailure",
                ));
            }
            "-continueOnFailure" => continue_on_failure = true,
            "-tasks"
                if !listing && requested.is_empty() && skip.is_empty() && !continue_on_failure =>
            {
                listing = true;
            }
            "-tasks" => {
                return Err(argument_error(
                    span,
                    "specify -tasks once and without named tasks or run options",
                ));
            }
            "-verbosity" => {
                if options.verbosity.is_some() {
                    return Err(argument_error(span, "specify -verbosity only once"));
                }
                let (level, level_span) = args
                    .next()
                    .ok_or_else(|| argument_error(span, "-verbosity needs a level"))??;
                option_span.get_or_insert(span);
                options.verbosity = Some(BuildVerbosity::parse(&level).ok_or_else(|| {
                    argument_error(
                        level_span,
                        format!(
                            "-verbosity level must be None, Terse, Concise, Detailed or Verbose, not {level:?}"
                        ),
                    )
                })?);
            }
            "-parallel" => {
                options.parallel = true;
                option_span.get_or_insert(span);
            }
            "-ui" => {
                options.ui = true;
                option_span.get_or_insert(span);
            }
            "-init" => {
                init.get_or_insert(span);
            }
            option if option.starts_with('-') => {
                return Err(argument_error(
                    span,
                    format!("unsupported buildtool option {option:?}"),
                ));
            }
            // `-tasks all` also lists the members of task groups.
            "all" if listing && !listed_all => listed_all = true,
            _ if listing => {
                return Err(argument_error(span, "-tasks does not select named tasks"));
            }
            _ => {
                let (name, arguments) = split_task_word(&word, span)?;
                requested.push(name);
                task_arguments.push(arguments);
            }
        }
    }
    if let Some(init_span) = init.filter(|_| {
        listing
            || build_file.is_some()
            || !requested.is_empty()
            || !skip.is_empty()
            || continue_on_failure
            || options != BuildToolOptions::default()
    }) {
        return Err(argument_error(
            init_span,
            "-init cannot be combined with tasks or other options",
        ));
    }
    if let Some(option_span) = option_span.filter(|_| listing) {
        return Err(argument_error(
            option_span,
            "-tasks cannot be combined with -verbosity, -parallel or -ui",
        ));
    }
    if task_arguments.iter().all(Vec::is_empty) {
        task_arguments.clear();
    }
    Ok(BuildToolCommand {
        build_file,
        action: if init.is_some() {
            BuildToolAction::Init
        } else if listed_all {
            BuildToolAction::ListAll
        } else if listing {
            BuildToolAction::List
        } else {
            BuildToolAction::run_with_failure_policy(requested, skip, continue_on_failure)
        },
        task_arguments,
        options,
    })
}

/// Split `test("tests",OutputDetail="concise")` into the task name and its
/// literal arguments. A word without parentheses has no arguments.
fn split_task_word(
    word: &str,
    span: Span,
) -> Result<(String, Vec<BuildToolTaskArgument>), BuildToolArgumentError> {
    let Some(open) = word.find('(') else {
        return Ok((word.to_owned(), Vec::new()));
    };
    let name = &word[..open];
    let Some(body) = word[open + 1..].strip_suffix(')') else {
        return Err(argument_error(
            span,
            format!("task arguments of {name:?} must end with ')'"),
        ));
    };
    if name.is_empty() {
        return Err(argument_error(span, "task arguments need a task name"));
    }
    let mut arguments = Vec::new();
    for item in split_top_level_commas(body, span)? {
        let item = item.trim();
        if item.is_empty() {
            if body.trim().is_empty() {
                break;
            }
            return Err(argument_error(span, "empty task argument"));
        }
        if let Some((key, value)) = name_value(item) {
            arguments.push(BuildToolTaskArgument::String(key.to_owned()));
            arguments.push(task_literal(value.trim(), span)?);
        } else {
            arguments.push(task_literal(item, span)?);
        }
    }
    Ok((name.to_owned(), arguments))
}

fn split_top_level_commas(body: &str, span: Span) -> Result<Vec<&str>, BuildToolArgumentError> {
    let mut items = Vec::new();
    let mut quote = None;
    let mut start = 0;
    let mut chars = body.char_indices().peekable();
    while let Some((index, ch)) = chars.next() {
        match quote {
            Some(open) if ch == open => {
                // A doubled quote stays inside the literal.
                if chars.peek().is_some_and(|&(_, next)| next == open) {
                    chars.next();
                } else {
                    quote = None;
                }
            }
            Some(_) => {}
            None if ch == '"' || ch == '\'' => quote = Some(ch),
            None if ch == ',' => {
                items.push(&body[start..index]);
                start = index + 1;
            }
            None => {}
        }
    }
    if quote.is_some() {
        return Err(argument_error(span, "unterminated text in task arguments"));
    }
    items.push(&body[start..]);
    Ok(items)
}

/// `Name=Value` with an identifier name; `==` is not a name-value pair.
fn name_value(item: &str) -> Option<(&str, &str)> {
    let (key, value) = item.split_once('=')?;
    let key = key.trim();
    (!value.starts_with('=')
        && key.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
        && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
    .then_some((key, value))
}

fn task_literal(text: &str, span: Span) -> Result<BuildToolTaskArgument, BuildToolArgumentError> {
    for (quote, make) in [
        (
            '"',
            BuildToolTaskArgument::String as fn(String) -> BuildToolTaskArgument,
        ),
        ('\'', BuildToolTaskArgument::Char),
    ] {
        if let Some(body) = text
            .strip_prefix(quote)
            .and_then(|rest| rest.strip_suffix(quote))
            .filter(|_| text.len() >= 2)
        {
            return Ok(make(
                body.replace(&format!("{quote}{quote}"), &quote.to_string()),
            ));
        }
    }
    match text {
        "true" => return Ok(BuildToolTaskArgument::Logical(true)),
        "false" => return Ok(BuildToolTaskArgument::Logical(false)),
        _ => {}
    }
    text.parse::<f64>()
        .ok()
        .map(BuildToolTaskArgument::Number)
        .ok_or_else(|| {
            argument_error(
                span,
                format!("task argument {text:?} must be text in quotes, a number, true or false"),
            )
        })
}

/// Decode the exact word even when a local or path function wins resolution.
pub fn command_word(arg: &Expr) -> Result<String, BuildToolArgumentError> {
    let Expr::String(literal, _) = arg else {
        return Err(argument_error(
            arg.span(),
            "expected a literal buildtool word",
        ));
    };
    let text = literal
        .strip_prefix('"')
        .and_then(|body| body.strip_suffix('"'))
        .map(|body| body.replace("\"\"", "\""))
        .or_else(|| {
            literal
                .strip_prefix('\'')
                .and_then(|body| body.strip_suffix('\''))
                .map(|body| body.replace("''", "'"))
        })
        .ok_or_else(|| argument_error(arg.span(), "expected a quoted command literal"))?;
    Ok(text)
}

fn validate_word(text: &str, span: Span) -> Result<(), BuildToolArgumentError> {
    if text.is_empty() || text.contains('\0') {
        return Err(argument_error(
            span,
            "buildtool words must be nonempty and contain no NUL",
        ));
    }
    Ok(())
}

fn argument_error(span: Span, message: impl Into<String>) -> BuildToolArgumentError {
    BuildToolArgumentError {
        span,
        message: message.into(),
    }
}
