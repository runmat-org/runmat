use super::*;
use runmat_value::Value;

/// What a test does with an answer that is handed over.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// Use it, as the interpreter does.
    Use,
    /// Find the candidates again, as if there were none.
    Ignore,
    /// Find the candidates again and require the same function.
    Compare,
}

thread_local! {
    static MODE: Cell<Mode> = const { Cell::new(Mode::Use) };
    static SEEN: Cell<usize> = const { Cell::new(0) };
}

pub(super) fn observe(
    port: &Arc<SemanticNameCandidates>,
    name: &str,
    answer: Option<Option<usize>>,
) -> Option<Option<usize>> {
    let held = answer?;
    SEEN.set(SEEN.get() + 1);
    match MODE.get() {
        Mode::Use => answer,
        Mode::Ignore => None,
        Mode::Compare => {
            let again = port(name).first().map(|first| first.function);
            assert_eq!(held, again, "{name}");
            answer
        }
    }
}

/// Every number and text the program leaves, or its error, and how many answers were handed over.
fn run(source: &str, mode: Mode) -> (Result<Vec<String>, String>, usize) {
    let ast = runmat_parser::parse(source).unwrap();
    let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty()).unwrap();
    let mir = runmat_mir::lowering::lower_assembly(&hir.assembly).unwrap();
    let entry = hir.assembly.entrypoints[0].id;
    let bytecode = crate::compile(&hir.assembly, &mir, entry).unwrap();
    let runtime = runmat_runtime::context::RuntimeContext::new(std::rc::Rc::new(
        runmat_runtime::execution::RuntimeExecutionService::new(),
    ))
    .with_program_sources([runmat_runtime::source_context::ProgramSourceRecord {
        ordinal: runmat_types::ProgramSourceId(0),
        name: "/tmp/names.m".into(),
        fullpath_name: None,
        text: source.into(),
    }])
    .unwrap();
    MODE.set(mode);
    SEEN.set(0);
    let result = stacker::grow(64 << 20, || {
        let vars = vec![Value::Num(0.0); bytecode.var_count];
        let execution = futures::executor::block_on(crate::interpret_workspace(
            &bytecode,
            crate::InterpreterVars::from_owned(vars),
            Some("<main>"),
            runtime,
            None,
            None,
        ));
        let outcome = execution.outcome?;
        drop(execution.workspace);
        let crate::InterpreterOutcome::Completed(completion) = outcome;
        completion.with_owned(|completion| {
            let values = completion
                .values
                .into_owned()
                .map_err(|_| runmat_runtime::RuntimeError::new("the frame was retained"))?;
            runmat_runtime::execution::RootedValues::new(values)
                .map_err(|error| error.into_runtime_error())
        })
    });
    MODE.set(Mode::Use);
    let shown = result
        .map(|values| {
            values
                .iter()
                .filter_map(|value| match value {
                    Value::Num(number) => Some(number.to_string()),
                    Value::CharArray(text) => text.row_string(),
                    Value::String(text) => Some(text.display().to_string()),
                    _ => None,
                })
                .collect()
        })
        .map_err(|error| error.message().to_owned());
    (shown, SEEN.get())
}

/// A name gives the same function whether an outer frame's resolver takes the answer it is
/// handed or finds the candidates again.
#[test]
fn a_name_means_the_same_function_either_way() {
    for (source, expected) in [
        // A handle made from text, called by an inner function.
        (
            "v = outer(3);\nfunction r = outer(x)\nf = str2func('twice'); r = inner(f, x);\nend\nfunction r = inner(f, x)\nr = f(x) + feval('twice', x);\nend\nfunction r = twice(x)\nr = 2 * x;\nend\n",
            Ok("12"),
        ),
        // A local function in front of a builtin of the same name, and the builtin behind it. The
        // right value is a known fault: `a_local_function_comes_before_a_builtin`.
        (
            "v = outer(9);\nfunction r = outer(x)\nr = inner(x);\nend\nfunction r = inner(x)\nf = str2func('sqrt'); g = str2func('abs'); r = f(x) + feval('sqrt', x) + g(-1);\nend\nfunction r = sqrt(x)\nr = 100 * x;\nend\n",
            Ok(""),
        ),
        // Nested functions, and a variable that hides a function.
        (
            "v = outer(2);\nfunction r = outer(x)\nk = 10;\nr = deep(x) + shadow(x);\nfunction q = deep(y)\nh = str2func('helper'); q = k * y + h(y);\nend\nend\nfunction r = shadow(x)\nhelper = [5 6 7]; f = str2func('helper'); r = helper(x) + f(x);\nend\nfunction r = helper(x)\nr = x + 1;\nend\n",
            Ok("32"),
        ),
        // Text run in an inner frame, and handles through cellfun and arrayfun.
        (
            "v = outer(4);\nfunction r = outer(x)\nr = eval('inner(x)') + sum(cellfun(@(c) inner(c), {1, 2}));\nend\nfunction r = inner(x)\nr = sum(arrayfun(str2func('step'), [x x]));\nend\nfunction r = step(x)\nr = x + 0.5;\nend\n",
            Ok("17"),
        ),
        // A function that calls itself through a handle made from its own name.
        (
            "v = down(6);\nfunction r = down(n)\nif n == 0, r = 1; return; end\nf = str2func('down'); r = 1 + f(n - 1);\nend\n",
            Ok("7"),
        ),
        // A name that no frame knows.
        (
            "v = outer(1);\nfunction r = outer(x)\nr = inner(x);\nend\nfunction r = inner(x)\nf = str2func('thereIsNoSuchName'); r = f(x);\nend\n",
            Err("thereIsNoSuchName"),
        ),
    ] {
        let (used, seen) = run(source, Mode::Use);
        let (ignored, _) = run(source, Mode::Ignore);
        let (compared, _) = run(source, Mode::Compare);
        assert_eq!(used, ignored, "{source}");
        assert_eq!(used, compared, "{source}");
        assert!(seen > 0, "no answer was handed over: {source}");
        match (&used, expected) {
            (Ok(values), Ok(value)) => {
                assert!(value.is_empty() || values.iter().any(|shown| shown == value), "{values:?} {source}")
            }
            (Err(error), Err(name)) => assert!(error.contains(name), "{error}"),
            (other, _) => panic!("{other:?} {source}"),
        }
    }
}

/// Each frame adds one lookup in every frame outside it, and no more.
#[test]
fn a_lookup_does_not_double_with_every_frame() {
    let source = "v = down(60);\nfunction r = down(n)\nif n == 0, r = 1; return; end\nf = str2func('down'); r = 1 + f(n - 1);\nend\n";
    let (values, seen) = run(source, Mode::Use);
    assert!(values.unwrap().iter().any(|value| value == "61"));
    assert!(seen < 100_000, "{seen}");
}

/// A local function hides a builtin of its name, however it is called.
#[test]
#[ignore = "known fault: str2func and feval don't both pick the local function"]
fn a_local_function_comes_before_a_builtin() {
    let source = |call: &str| {
        format!("v = outer(9);\nfunction r = outer(x)\n{call}\nend\nfunction r = sqrt(x)\nr = 100 * x;\nend\n")
    };
    let mut wrong = Vec::new();
    for (call, right) in [
        ("r = sqrt(x);", "900"),
        ("r = feval('sqrt', x);", "900"),
        ("f = str2func('sqrt'); r = f(x);", "900"),
        ("f = @sqrt; r = f(x);", "900"),
        (
            "f = str2func('sqrt'); r = f(x) + feval('sqrt', x) + 1;",
            "1801",
        ),
    ] {
        let (values, _) = run(&source(call), Mode::Use);
        if !values.as_ref().unwrap().iter().any(|shown| shown == right) {
            wrong.push(format!("{call} -> {values:?}, not {right}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
