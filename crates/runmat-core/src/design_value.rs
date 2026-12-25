//! One design value: the call of an `.m` function, and what the person reads about an error in
//! it. Every app uses this, so a design has the same numbers and the same messages in all of them.

use crate::ComputeError;
use runmat_language::m_calls::strip_comment_and_strings;
use std::path::Path;

/// The call of `function` on `arguments`.
#[derive(Clone, Debug)]
pub struct DesignCall {
    /// The path and text of the function's file, then of the ones it uses.
    sources: Vec<(String, String)>,
    pub function: String,
    arguments: Vec<f64>,
}

impl DesignCall {
    pub fn new(sources: Vec<(String, String)>, function: String, arguments: Vec<f64>) -> Self {
        let sources = sources
            .into_iter()
            .map(|(path, text)| (path, closed(text)))
            .collect();
        Self {
            sources,
            function,
            arguments,
        }
    }

    /// The script that makes the call.
    pub fn script(&self) -> String {
        let args: Vec<String> = self.arguments.iter().map(|a| format!("{a:e}")).collect();
        format!("{}({})\n", self.function, args.join(", "))
    }

    /// The files whose functions the session is given. It finds a package function (`cams.lift`)
    /// on its search path.
    pub fn given(&self) -> &[(String, String)] {
        if self.function.contains('.') {
            &[]
        } else {
            &self.sources
        }
    }

    /// The file and line of byte `at` of the source called `name`.
    pub fn line(&self, (name, at): &(String, usize)) -> Option<(String, usize)> {
        let (file, text) = self.sources.iter().find(|(file, _)| file == name)?;
        Some((file.clone(), line_of(text, *at)))
    }
}

/// The line of byte `at` of `text`, counted from one.
pub(crate) fn line_of(text: &str, at: usize) -> usize {
    let before = &text.as_bytes()[..at.min(text.len())];
    before.iter().filter(|byte| **byte == b'\n').count() + 1
}

/// The folder `function` is found from, when it is in `file`: the file's own, and for a package
/// function (`cams.lift`) the one that holds its packages.
pub fn functions_folder<'a>(file: &'a Path, function: &str) -> Option<&'a Path> {
    file.ancestors().nth(function.split('.').count())
}

/// What the person reads about `error`: `file:line: message` when it came from a file.
pub fn explain(error: &ComputeError) -> String {
    match &error.at {
        Some((file, line)) => format!("{file}:{line}: {}", error.message),
        None => error.to_string(),
    }
}

/// Whether the first code line of `text` is a `function` line (a function file, not a script
/// or a class file).
pub(crate) fn is_function_file(text: &str) -> bool {
    text.lines()
        .map(|line| strip_comment_and_strings(line).trim().to_owned())
        .find(|line| !line.is_empty())
        .is_some_and(|line| {
            line == "function" || line.starts_with("function ") || line.starts_with("function[")
        })
}

/// `text` with an `end` for each function when the file leaves them open. The added words change
/// no line's number.
fn closed(text: String) -> String {
    if !is_function_file(&text) || functions_are_closed(&text) {
        return text;
    }
    let mut closed = String::with_capacity(text.len() + 64);
    let mut first = true;
    for line in text.lines() {
        if starts_function(line) && !std::mem::take(&mut first) {
            closed.push_str("end; ");
        }
        closed.push_str(line);
        closed.push('\n');
    }
    closed.push_str("end\n");
    closed
}

/// The code words of `line` outside comments, strings and brackets, with the bracket depth at
/// its end carried in `depth`.
fn code_words(line: &str, depth: &mut i32) -> Vec<String> {
    let code = strip_comment_and_strings(line);
    let mut words = Vec::new();
    let mut word = String::new();
    for c in code.chars().chain(std::iter::once(' ')) {
        if c.is_alphanumeric() || c == '_' {
            word.push(c);
            continue;
        }
        if !word.is_empty() {
            if *depth == 0 && !word.starts_with(|c: char| c.is_ascii_digit()) {
                words.push(std::mem::take(&mut word));
            }
            word.clear();
        }
        match c {
            '(' | '[' | '{' => *depth += 1,
            ')' | ']' | '}' => *depth = (*depth - 1).max(0),
            _ => {}
        }
    }
    words
}

fn starts_function(line: &str) -> bool {
    let code = strip_comment_and_strings(line);
    let code = code.trim_start();
    code == "function" || code.starts_with("function ") || code.starts_with("function[")
}

/// Whether the functions of a function file close with `end`: MATLAB requires all or none to.
/// The file's statement-level `end`s match its blocks with the functions counted, or without.
fn functions_are_closed(text: &str) -> bool {
    const OPENERS: [&str; 7] = ["if", "for", "parfor", "while", "switch", "try", "spmd"];
    let (mut depth, mut blocks, mut functions, mut ends) = (0, 0, 0, 0);
    for line in text.lines() {
        for word in code_words(line, &mut depth) {
            match word.as_str() {
                "function" => functions += 1,
                "end" => ends += 1,
                w if OPENERS.contains(&w) => blocks += 1,
                _ => {}
            }
        }
    }
    functions == 0 || ends >= blocks + functions
}
