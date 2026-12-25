//! One design value: the call of an `.m` function, the script it runs as, and the place an error
//! in it has in the function's own files. Every app uses this, so a design has the same numbers
//! and the same messages in all of them.

use crate::ComputeError;
use runmat_language::m_calls::strip_comment_and_strings;
use std::path::Path;

/// The folder `function` is found from, when it is in `file`: the file's own, and for a package
/// function (`cams.lift`) the one that holds its packages.
pub fn functions_folder<'a>(file: &'a Path, function: &str) -> Option<&'a Path> {
    file.ancestors().nth(function.split('.').count())
}

/// What the person reads about `error`: `file:line: message` when it came from one of `sources`.
pub fn explain(script: &str, sources: &[(String, String)], error: &ComputeError) -> String {
    let place = error
        .at
        .and_then(|at| source_line(script, sources, at))
        // Evaluated text has no place in a file: name the line that evaluates it.
        .or_else(|| {
            error.callstack.iter().rev().find_map(|frame| {
                let line = frame.rsplit(':').nth(1)?.parse::<usize>().ok()?;
                let at = script
                    .split_inclusive('\n')
                    .take(line.checked_sub(1)?)
                    .map(str::len)
                    .sum();
                source_line(script, sources, at)
            })
        });
    match place {
        Some((file, line)) => format!("{file}:{line}: {}", error.message),
        None => error.to_string(),
    }
}

/// The script that calls `function` on `arguments`: the call, then each function file of
/// `sources` as local functions. Scripts and class files in the folder are left out, and a file
/// whose functions have no closing `end` gets one after each, so the local functions close
/// where the file's functions do.
pub fn value_script(sources: &[(String, String)], function: &str, arguments: &[f64]) -> String {
    let args: Vec<String> = arguments.iter().map(|a| format!("{a:e}")).collect();
    let mut script = format!("{function}({})\n", args.join(", "));
    if function.contains('.') {
        // A package function is called from its file: a local function has no package.
        return script;
    }
    for (_, text) in sources.iter().filter(|(_, text)| is_function_file(text)) {
        script.push('\n');
        if functions_are_closed(text) {
            script.push_str(text);
        } else {
            let mut first = true;
            for line in text.lines() {
                if starts_function(line) {
                    if !first {
                        script.push_str("end\n");
                    }
                    first = false;
                }
                script.push_str(line);
                script.push('\n');
            }
            script.push_str("end");
        }
        script.push('\n');
    }
    script
}

/// The file and line that byte `at` of a [`value_script`] came from. The script is the call, then
/// each function file after an empty line, with an `end` added where a file leaves its functions
/// open.
pub fn source_line(
    script: &str,
    sources: &[(String, String)],
    at: usize,
) -> Option<(String, usize)> {
    let wanted = script.get(..at)?.matches('\n').count();
    let written: Vec<&str> = script.lines().collect();
    let mut next = 1;
    for (path, text) in sources.iter().filter(|(_, text)| is_function_file(text)) {
        next += 1; // The empty line before the file.
        for (index, line) in text.lines().enumerate() {
            while written.get(next).is_some_and(|written| *written != line) {
                next += 1;
            }
            if next == wanted {
                return Some((path.clone(), index + 1));
            }
            next += 1;
        }
        if !functions_are_closed(text) {
            next += 1; // The last function's `end`.
        }
    }
    None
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

/// Whether the first code line of `text` is a `function` line (a function file, not a script
/// or a class file).
fn is_function_file(text: &str) -> bool {
    text.lines()
        .map(|line| strip_comment_and_strings(line).trim().to_owned())
        .find(|line| !line.is_empty())
        .is_some_and(|line| {
            line == "function" || line.starts_with("function ") || line.starts_with("function[")
        })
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
