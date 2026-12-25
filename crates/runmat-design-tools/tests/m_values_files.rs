//! Each function file of a design value is a source of its own, as in an ordinary run: its local
//! functions are its own, and an error in it names it and its line.
#![cfg(feature = "m-values")]

use runmat_design_tools::inspect::m_values::SessionRunner;
use runmat_filesystem::NativeFsProvider;
use std::path::PathBuf;
use std::sync::Arc;

/// A project's folder, removed when the test ends.
struct Project(PathBuf);

impl Drop for Project {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The value of `function()` in a project of `files`. The first of them is the function's.
fn value(name: &str, files: &[(&str, &str)], function: &str) -> Result<Vec<f64>, String> {
    let folder = format!("runmat-value-files-{}-{name}", std::process::id());
    let root = std::env::temp_dir().canonicalize().unwrap().join(folder);
    let project = Project(root);
    let mut sources = Vec::new();
    for (path, text) in files {
        let path = project.0.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, text).unwrap();
        sources.push((path.to_string_lossy().into_owned(), (*text).to_owned()));
    }
    SessionRunner::for_project(Arc::new(NativeFsProvider), project.0.clone())
        .call_until(&sources, function, &[], &|| false)
        .map_err(|error| error.message)
}

#[test]
fn local_functions_of_the_same_name_stay_with_their_files() {
    let files = [
        (
            "total.m",
            "function v = total()\nv = left() + right() + scale();\nend\nfunction s = scale()\ns = 1;\nend\n",
        ),
        // No closing `end`s in this one.
        ("left.m", "function v = left()\nv = scale();\n\nfunction s = scale()\ns = 20;\n"),
        (
            "right.m",
            "function v = right()\nv = feval(@scale);\nend\nfunction s = scale()\ns = 300;\nend\n",
        ),
    ];
    assert_eq!(value("same", &files, "total"), Ok(vec![321.0]));
}

#[test]
fn a_local_function_goes_before_a_file_of_the_same_name() {
    let files = [
        (
            "total.m",
            "function v = total()\nv = left() + scale();\nend\n",
        ),
        (
            "left.m",
            "function v = left()\nv = scale();\nend\nfunction s = scale()\ns = 20;\nend\n",
        ),
        ("scale.m", "function s = scale()\ns = 1;\nend\n"),
    ];
    assert_eq!(value("file", &files, "total"), Ok(vec![21.0]));
}

#[test]
fn a_folder_function_is_found_however_it_is_called() {
    let helper = ("helper.m", "function v = helper(x)\nv = x + 1;\nend\n");
    for call in [
        "helper(1)",
        "feval('helper', 1)",
        "feval(@helper, 1)",
        "feval(str2func('helper'), 1)",
        "cellfun(@helper, {1})",
        "arrayfun(@(x) helper(x), 1)",
        "eval('helper(1)')",
        "nargin('helper') + 1",
    ] {
        let text = format!("function v = f()\nv = {call};\nend\n");
        let result = value("calls", &[("f.m", &text), helper], "f");
        assert_eq!(result, Ok(vec![2.0]), "{call}");
    }
}

/// The function's own folder goes before the language's functions, and `private` before both.
#[test]
fn a_folder_function_goes_before_a_function_of_the_language() {
    let main = ("f.m", "function v = f()\nv = hypot(3, 4);\nend\n");
    let folder = ("hypot.m", "function v = hypot(a, b)\nv = a * b;\nend\n");
    let private = (
        "private/hypot.m",
        "function v = hypot(a, b)\nv = a - b;\nend\n",
    );
    assert_eq!(value("own", &[main, folder], "f"), Ok(vec![12.0]));
    assert_eq!(
        value("private", &[main, folder, private], "f"),
        Ok(vec![-1.0])
    );
}

#[test]
fn an_error_names_the_file_it_is_in() {
    let main = ("f.m", "function v = f()\n\n\n\nv = helper(1);\nend\n");
    for (name, helper, says) in [
        (
            "raised",
            "function v = helper(x)\nerror('too wide');\nend\n",
            "helper.m:2: too wide",
        ),
        (
            "local",
            "function v = helper(x)\nv = inner(x);\nend\nfunction v = inner(x)\nv = x;\nerror('too thin');\nend\n",
            "helper.m:6: too thin",
        ),
        (
            "evaluated",
            "function v = helper(x)\nv = x;\neval('error(''too long'')');\nend\n",
            "helper.m:3: too long",
        ),
        ("syntax", "function v = helper(x)\nv = x;\nv = (;\nend\n", "helper.m:3: "),
        (
            "undefined",
            "function v = helper(x)\nv = x;\nv = noSuchThing;\nend\n",
            "helper.m:3: ",
        ),
    ] {
        let error = value(name, &[main, ("helper.m", helper)], "f").unwrap_err();
        assert!(error.contains(says), "{name}: {error}");
        assert!(!error.contains("f.m:"), "{name}: {error}");
    }
}

#[test]
fn an_error_in_a_class_file_names_it() {
    let main = (
        "f.m",
        "function v = f()\n\n\n\n\n\n\n\nv = Beam().width();\nend\n",
    );
    for (name, body, line) in [
        ("raised", "error('no width');", 5),
        ("undefined", "v = noSuchThing;", 5),
        ("syntax", "v = (;", 5),
    ] {
        let class = format!(
            "classdef Beam\n  methods\n    function v = width(self)\n      v = 1;\n      {body}\n    end\n  end\nend\n"
        );
        let error = value(&format!("class-{name}"), &[main, ("Beam.m", &class)], "f").unwrap_err();
        assert!(
            error.contains(&format!("Beam.m:{line}: ")),
            "{name}: {error}"
        );
    }
}

#[test]
fn an_error_in_a_package_function_names_its_file() {
    let main = ("f.m", "function v = f()\n\n\nv = cams.lift();\nend\n");
    let lift = (
        "+cams/lift.m",
        "function v = lift()\nv = 1;\nerror('no lift');\nend\n",
    );
    let error = value("package", &[main, lift], "f").unwrap_err();
    assert!(error.contains("lift.m:3: no lift"), "{error}");
}
