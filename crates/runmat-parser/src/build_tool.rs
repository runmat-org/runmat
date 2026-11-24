//! Argument projection for a language call that has resolved to buildtool.
//!
//! Parsing a command establishes its words, not that the identifier denotes the
//! tool. Hosts must use normal name resolution and selected project authority.

use std::fmt;

use crate::{Expr, Span};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BuildToolCommand {
    pub build_file: Option<String>,
    pub action: BuildToolAction,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BuildToolAction {
    /// List task names and descriptions without invoking them.
    List,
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
        !matches!(self, Self::List)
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
            option if option.starts_with('-') => {
                return Err(argument_error(
                    span,
                    format!("unsupported buildtool option {option:?}"),
                ));
            }
            // `-tasks all` also lists the tasks inside task groups. A plan
            // without task groups lists the same tasks as `-tasks`.
            "all" if listing && !listed_all => listed_all = true,
            _ if listing => {
                return Err(argument_error(span, "-tasks does not select named tasks"));
            }
            _ => requested.push(word),
        }
    }
    Ok(BuildToolCommand {
        build_file,
        action: if listing {
            BuildToolAction::List
        } else {
            BuildToolAction::run_with_failure_policy(requested, skip, continue_on_failure)
        },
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
