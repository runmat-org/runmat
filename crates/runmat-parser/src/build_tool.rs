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
    let mut build_file = None;
    let mut listing = false;
    let mut requested = Vec::new();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let word = command_word(arg)?;
        match word.as_str() {
            "-buildFile" => {
                if build_file.is_some() {
                    return Err(argument_error(arg, "specify -buildFile only once"));
                }
                let selection = args
                    .next()
                    .ok_or_else(|| argument_error(arg, "-buildFile needs a path"))?;
                let path = command_word(selection)?;
                if path.starts_with('-') {
                    return Err(argument_error(
                        selection,
                        "-buildFile needs a path; use ./ for a path starting with '-'",
                    ));
                }
                build_file = Some(path);
            }
            "-tasks" if !listing && requested.is_empty() => listing = true,
            "-tasks" => {
                return Err(argument_error(
                    arg,
                    "specify -tasks once and without named tasks",
                ));
            }
            option if option.starts_with('-') => {
                return Err(argument_error(
                    arg,
                    format!("unsupported buildtool option {option:?}"),
                ));
            }
            "all" if listing => {
                return Err(argument_error(
                    arg,
                    "buildtool -tasks all requires delegated task groups",
                ));
            }
            _ if listing => {
                return Err(argument_error(arg, "-tasks does not select named tasks"));
            }
            _ => requested.push(word),
        }
    }
    Ok(BuildToolCommand {
        build_file,
        action: if listing {
            BuildToolAction::List
        } else {
            BuildToolAction::Run(requested)
        },
    })
}

fn command_word(arg: &Expr) -> Result<String, BuildToolArgumentError> {
    let Expr::String(literal, _) = arg else {
        return Err(argument_error(arg, "expected a literal buildtool word"));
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
        .ok_or_else(|| argument_error(arg, "expected a quoted command literal"))?;
    if text.is_empty() || text.contains('\0') {
        return Err(argument_error(
            arg,
            "buildtool words must be nonempty and contain no NUL",
        ));
    }
    Ok(text)
}

fn argument_error(arg: &Expr, message: impl Into<String>) -> BuildToolArgumentError {
    BuildToolArgumentError {
        span: arg.span(),
        message: message.into(),
    }
}
