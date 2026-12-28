//! Design values from `.m` functions (report 12 §2.3–2.6): resolution through the folder scope,
//! named arguments in declared order, the determinism checks and the cache.

use runmat_cad::ids::{InputName, LetName};
use runmat_cad::modules::ModuleScope;
use runmat_cad::syntax::parse_part;
use runmat_cad::units::Units;
use runmat_cad::value::m_functions::{effect_of, parameters_of, MFunctions, MRunner};
use runmat_cad::value::{DynamicCall, DynamicValueEvaluator, Evaluator, ValueError};
use std::cell::Cell;
use std::collections::BTreeMap;

/// Runs the few functions these tests define, by name, and counts calls.
struct Fake {
    calls: Cell<usize>,
    drift: bool,
}

impl MRunner for Fake {
    fn call(
        &self,
        sources: &[(String, String)],
        function: &str,
        args: &[f64],
    ) -> Result<Vec<f64>, String> {
        self.calls.set(self.calls.get() + 1);
        assert!(
            sources[0].1.contains(&format!("= {function}(")),
            "{function} is defined first"
        );
        match function {
            // A cam's base radius from its lift, rise angle and largest pressure angle.
            "camBaseRadius" => {
                let (lift, rise, max_pressure) = (args[0], args[1], args[2]);
                let base =
                    std::f64::consts::PI * lift / (2.0 * rise * max_pressure.tan()) - lift / 2.0;
                Ok(vec![
                    base + if self.drift {
                        self.calls.get() as f64
                    } else {
                        0.0
                    },
                ])
            }
            "lift" => Ok(vec![args[0] * 2.0]),
            "profile" => Ok(vec![1.0, 2.0]),
            "liveWind" => Ok(vec![7.0]),
            other => Err(format!("no {other}")),
        }
    }
    fn runtime_version(&self) -> String {
        "test".into()
    }
}

fn files() -> BTreeMap<String, String> {
    [
        ("runmat.toml", "[project]\n"),
        (
            "cam/cam.part",
            "part cam {\n    input lift : length = 8 mm\n    let base = camBaseRadius(rise = 120 deg, lift = input.lift, max_pressure = 30 deg) as m\n    let tip = cams.lift(2 mm) as m\n}\n",
        ),
        (
            "cam/camBaseRadius.m",
            "function r = camBaseRadius(lift, rise, max_pressure)\n% Base radius that keeps the pressure angle under max_pressure (harmonic rise).\nr = pi * lift / (2 * rise * tan(max_pressure)) - lift / 2;\nend\n",
        ),
        ("cam/helper.m", "function y = helper(x)\ny = x;\nend\n"),
        ("+cams/lift.m", "function s = lift(x)\ns = 2 * x;\nend\n"),
        ("cam/profile.m", "function p = profile()\np = [1 2];\nend\n"),
        ("cam/liveWind.m", "function v = liveWind()\nv = readmatrix('wind.csv');\nend\n"),
    ]
    .into_iter()
    .map(|(p, t)| (p.to_string(), t.to_string()))
    .collect()
}

fn scope(files: &BTreeMap<String, String>) -> ModuleScope {
    ModuleScope::from_files(files.iter().map(|(p, t)| (p.as_str(), t.as_str())))
}

#[test]
fn a_part_dimension_comes_from_a_same_folder_function_with_named_arguments() {
    let files = files();
    let scope = scope(&files);
    let runner = Fake {
        calls: Cell::new(0),
        drift: false,
    };
    let m = MFunctions::new(&scope, &files, "cam/cam.part", &runner);
    let f = m.resolve("camBaseRadius").unwrap();
    assert_eq!(f.file, "cam/camBaseRadius.m");
    assert_eq!(f.parameters, ["lift", "rise", "max_pressure"]);

    let doc = parse_part("cam/cam.part", &files["cam/cam.part"])
        .document
        .unwrap();
    let ev = Evaluator {
        units: &Units,
        dynamic: &m,
    };
    let env = ev.evaluate_env(&doc.inputs, &doc.lets, &BTreeMap::new());
    assert!(env.failed.is_empty(), "{:?}", env.failed);
    let (lift, rise, pa) = (0.008_f64, 120_f64.to_radians(), 30_f64.to_radians());
    let expected = std::f64::consts::PI * lift / (2.0 * rise * pa.tan()) - lift / 2.0;
    assert!((env.lets[&LetName::new("base")].si - expected).abs() < 1e-15);
    // `cams.lift` is `+cams/lift.m` in a folder above the part.
    assert!((env.lets[&LetName::new("tip")].si - 0.004).abs() < 1e-15);
    assert_eq!(env.inputs[&InputName::new("lift")].si, 0.008);

    // Each deterministic call ran twice (the bit-for-bit audit); a second evaluation is cached.
    let ran = runner.calls.get();
    assert_eq!(ran, 4);
    ev.evaluate_env(&doc.inputs, &doc.lets, &BTreeMap::new());
    assert_eq!(runner.calls.get(), ran);
}

#[test]
fn a_function_that_differs_between_runs_is_refused() {
    let files = files();
    let scope = scope(&files);
    let runner = Fake {
        calls: Cell::new(0),
        drift: true,
    };
    let m = MFunctions::new(&scope, &files, "cam/cam.part", &runner);
    let doc = parse_part("cam/cam.part", &files["cam/cam.part"])
        .document
        .unwrap();
    let env = Evaluator {
        units: &Units,
        dynamic: &m,
    }
    .evaluate_env(&doc.inputs, &doc.lets, &BTreeMap::new());
    match env
        .failed
        .get("let.base")
        .or_else(|| env.failed.get("base"))
    {
        Some(ValueError::DynamicFailed { message, .. }) => {
            assert!(message.contains("nondeterministic"), "{message}")
        }
        other => panic!("{other:?} in {:?}", env.failed),
    }
}

#[test]
fn effects_need_volatile_and_wrong_calls_say_what_the_function_takes() {
    let mut files = files();
    files.insert(
        "cam/cam.part".into(),
        "part cam {\n    let wind = liveWind() as m\n    let live = volatile liveWind() as m\n    let bad = camBaseRadius(lift = 1 mm, pitch = 2 deg) as m\n    let two = profile() as m\n    let none = missing(1) as m\n}\n".into(),
    );
    let scope = scope(&files);
    let runner = Fake {
        calls: Cell::new(0),
        drift: false,
    };
    let m = MFunctions::new(&scope, &files, "cam/cam.part", &runner);
    let doc = parse_part("cam/cam.part", &files["cam/cam.part"])
        .document
        .unwrap();
    let env = Evaluator {
        units: &Units,
        dynamic: &m,
    }
    .evaluate_env(&doc.inputs, &doc.lets, &BTreeMap::new());
    let failed = |name: &str| {
        env.failed
            .iter()
            .find(|(k, _)| k.ends_with(name))
            .map(|(_, e)| e.to_string())
            .unwrap_or_default()
    };
    assert!(
        failed("wind").contains("`readmatrix` (file access)")
            && failed("wind").contains("mark the use `volatile`"),
        "{}",
        failed("wind")
    );
    assert_eq!(env.lets[&LetName::new("live")].si, 7.0);
    assert!(
        failed("bad").contains("takes (lift, rise, max_pressure), not `pitch`"),
        "{}",
        failed("bad")
    );
    assert!(
        failed("two").contains("returned 2 numbers"),
        "{}",
        failed("two")
    );
    assert!(failed("none").contains("missing"), "{}", failed("none"));
}

/// Windows starts a resolved path with `\\?\`, written `//?/` in a workspace path.
#[test]
fn what_is_said_before_a_run_shows_paths_as_people_write_them() {
    let at = |path: &str| format!("//?/C:/w/{path}");
    let mut files: BTreeMap<String, String> =
        files().into_iter().map(|(p, t)| (at(&p), t)).collect();
    files.insert(at("cam/empty.m"), "x = 1;\n".into());
    files.insert(
        at("other/+gears/ratio.m"),
        "function r = ratio()\nr = 2;\nend\n".into(),
    );
    files.insert(
        at("cam/gone.m"),
        "function g = gone()\ng = 1;\nend\n".into(),
    );
    let scope = scope(&files);
    files.remove(&at("cam/gone.m"));
    let runner = Fake {
        calls: Cell::new(0),
        drift: false,
    };
    let m = MFunctions::new(&scope, &files, at("cam/cam.part"), &runner);

    for (function, says) in [
        (
            "empty",
            "`C:/w/cam/empty.m` has no `function … = empty(…)` line",
        ),
        ("gone", "`C:/w/cam/gone.m` is not in the workspace"),
        (
            "gears.ratio",
            "no `+gears` folder above `C:/w/cam` holds `ratio.m`",
        ),
    ] {
        assert_eq!(m.resolve(function).unwrap_err(), says);
    }
    let elsewhere = MFunctions::new(&scope, &files, at("nowhere/a.part"), &runner);
    assert_eq!(
        elsewhere.resolve("lift").unwrap_err(),
        "no folder `C:/w/nowhere`"
    );

    let call = DynamicCall {
        function: "liveWind".into(),
        arguments: Vec::new(),
        volatile: false,
    };
    assert_eq!(
        m.contract(&call).effect.as_deref(),
        Some("`readmatrix` (file access) in `C:/w/cam/liveWind.m`")
    );
    // The file itself keeps the path it is opened by.
    assert_eq!(m.resolve("liveWind").unwrap().file, at("cam/liveWind.m"));
}

#[test]
fn signatures_and_effects_read_from_the_text() {
    assert_eq!(
        parameters_of("function [a, b] = f(x, ~, y)\n", "f").unwrap(),
        ["x", "y"]
    );
    assert_eq!(
        parameters_of("function g\n", "g").unwrap(),
        Vec::<String>::new()
    );
    assert_eq!(
        effect_of("x = rand(3); % noise").as_deref(),
        Some("`rand` (unseeded randomness)")
    );
    assert_eq!(effect_of("s = 'tic toc'; % rand"), None);
    assert_eq!(effect_of("y = opts.load + x';"), None);
}

/// A runner whose function calls a MEX binary: the "binary" is a file on a simulated disk
/// holding the factor the function multiplies by, as a rebuilt library changes its result.
struct Interop {
    disk: std::cell::RefCell<BTreeMap<String, String>>,
    calls: Cell<usize>,
}

impl MRunner for Interop {
    fn call(
        &self,
        _sources: &[(String, String)],
        _function: &str,
        args: &[f64],
    ) -> Result<Vec<f64>, String> {
        self.calls.set(self.calls.get() + 1);
        let factor: f64 = self.disk.borrow()["gear/scale.mexa64"].parse().unwrap();
        Ok(vec![args[0] * factor])
    }
    fn runtime_version(&self) -> String {
        "test".into()
    }
    fn file_digest(&self, path: &str) -> Option<String> {
        self.disk
            .borrow()
            .get(path)
            .map(|bytes| format!("bytes:{bytes}"))
    }
}

/// Rebuilding the MEX binary a value function calls gives the value a new cache key: the next
/// evaluation runs the function again and returns the rebuilt library's result.
#[test]
fn rebuilding_a_mex_binary_recomputes_the_value() {
    let files: BTreeMap<String, String> = [
        ("runmat.toml", "[project]\n"),
        (
            "gear/gear.part",
            "part gear {\n    let pitch = gearPitch(module = 0.002) as m\n}\n",
        ),
        (
            "gear/gearPitch.m",
            "function p = gearPitch(module)\n% The pitch from a MEX scale.\np = scale(module);\nend\n",
        ),
    ]
    .into_iter()
    .map(|(p, t)| (p.to_string(), t.to_string()))
    .collect();
    let scope = scope(&files);
    let runner = Interop {
        disk: std::cell::RefCell::new(BTreeMap::from([(
            "gear/scale.mexa64".to_string(),
            "3".to_string(),
        )])),
        calls: Cell::new(0),
    };
    let m = MFunctions::new(&scope, &files, "gear/gear.part", &runner);
    let doc = parse_part("gear/gear.part", &files["gear/gear.part"])
        .document
        .unwrap();
    let ev = Evaluator {
        units: &Units,
        dynamic: &m,
    };
    let pitch = |ev: &Evaluator| {
        let env = ev.evaluate_env(&doc.inputs, &doc.lets, &BTreeMap::new());
        assert!(env.failed.is_empty(), "{:?}", env.failed);
        env.lets[&LetName::new("pitch")].si
    };
    assert!((pitch(&ev) - 0.006).abs() < 1e-15);
    let ran = runner.calls.get();
    // Unchanged binary: the cached value.
    assert!((pitch(&ev) - 0.006).abs() < 1e-15);
    assert_eq!(runner.calls.get(), ran);
    // Rebuilt binary: a new key, so the function runs again with the new library.
    runner
        .disk
        .borrow_mut()
        .insert("gear/scale.mexa64".into(), "5".into());
    assert!((pitch(&ev) - 0.010).abs() < 1e-15);
    assert!(runner.calls.get() > ran);
}

/// Keeps the names of the files a call was given.
struct Given(std::rc::Rc<std::cell::RefCell<Vec<String>>>);

impl MRunner for Given {
    fn call(&self, sources: &[(String, String)], _: &str, _: &[f64]) -> Result<Vec<f64>, String> {
        *self.0.borrow_mut() = sources.iter().map(|(path, _)| path.clone()).collect();
        Ok(vec![1.0])
    }
    fn runtime_version(&self) -> String {
        "test".into()
    }
}

/// A folder's other functions don't run with a value, so they don't count toward its limits.
#[test]
fn a_call_is_given_the_functions_it_uses() {
    let function = |name: &str, body: &str| {
        (
            format!("cam/{name}.m"),
            format!("function v = {name}()\nv = {body};\nend\n"),
        )
    };
    let mut files: BTreeMap<_, _> = [
        ("runmat.toml".to_owned(), "[project]\n".to_owned()),
        (
            "cam/cam.part".to_owned(),
            "part cam {\n    let a = first() as m\n}\n".to_owned(),
        ),
        function("first", "second()"),
        function("second", "feval('third')"),
        function("third", "1"),
    ]
    .into();
    files.extend((0..600).map(|n| function(&format!("unused{n}"), "1")));
    let given = std::rc::Rc::<std::cell::RefCell<Vec<String>>>::default();
    let scope = scope(&files);
    let runner = Given(given.clone());
    let m = MFunctions::new(&scope, &files, "cam/cam.part", &runner);
    let doc = parse_part("cam/cam.part", &files["cam/cam.part"])
        .document
        .unwrap();
    let ev = Evaluator {
        units: &Units,
        dynamic: &m,
    };
    let env = ev.evaluate_env(&doc.inputs, &doc.lets, &BTreeMap::new());
    assert!(env.failed.is_empty(), "{:?}", env.failed);
    assert_eq!(
        *given.borrow(),
        ["cam/first.m", "cam/second.m", "cam/third.m"]
    );
}

/// A runner whose function calls Python: it fails until that is allowed.
struct Programs {
    allowed: Cell<bool>,
    calls: Cell<usize>,
}

impl MRunner for Programs {
    fn call(&self, _: &[(String, String)], _: &str, args: &[f64]) -> Result<Vec<f64>, String> {
        self.calls.set(self.calls.get() + 1);
        if self.allowed.get() {
            Ok(vec![args[0] * 2.0])
        } else {
            Err("Python isn't allowed".into())
        }
    }
    fn runtime_version(&self) -> String {
        "test".into()
    }
    fn outside_code_allowed(&self, file: &str) -> bool {
        assert_eq!(file, "gear/gearPitch.m");
        self.allowed.get()
    }
}

/// A value computed with Python is used only while Python is allowed, and a refusal only while
/// it isn't.
#[test]
fn allowing_python_and_taking_it_back_recompute_the_value() {
    let files: BTreeMap<String, String> = [
        ("runmat.toml", "[project]\n"),
        (
            "gear/gear.part",
            "part gear {\n    let pitch = gearPitch(module = 0.002) as m\n}\n",
        ),
        (
            "gear/gearPitch.m",
            "function p = gearPitch(module)\np = double(py.gears.pitch(module));\nend\n",
        ),
    ]
    .into_iter()
    .map(|(p, t)| (p.to_string(), t.to_string()))
    .collect();
    let scope = scope(&files);
    let runner = Programs {
        allowed: Cell::new(false),
        calls: Cell::new(0),
    };
    let m = MFunctions::new(&scope, &files, "gear/gear.part", &runner);
    let doc = parse_part("gear/gear.part", &files["gear/gear.part"])
        .document
        .unwrap();
    let ev = Evaluator {
        units: &Units,
        dynamic: &m,
    };
    let pitch = || {
        let env = ev.evaluate_env(&doc.inputs, &doc.lets, &BTreeMap::new());
        env.lets.get(&LetName::new("pitch")).map(|pitch| pitch.si)
    };
    assert_eq!(pitch(), None);
    runner.allowed.set(true);
    assert_eq!(pitch(), Some(0.004));
    let ran = runner.calls.get();
    assert_eq!(pitch(), Some(0.004));
    assert_eq!(runner.calls.get(), ran);
    runner.allowed.set(false);
    assert_eq!(pitch(), None);
}

/// The app and the browser compile without the runtime beside them: a call that is never allowed
/// goes to the runtime, which says why.
#[test]
fn a_compile_without_the_runtime_asks_it_about_what_is_never_allowed() {
    let mut files = files();
    files.insert(
        "cam/home.m".into(),
        "function v = home()\nv = numel(getenv('HOME'));\nend\n".into(),
    );
    files.insert(
        "cam/cam.part".into(),
        "part cam {\n    let home = home() as m\n    let wind = liveWind() as m\n}\n".into(),
    );
    let scope = scope(&files);
    let (runner, pending) = runmat_cad::value::m_table::TableRunner::new(BTreeMap::new(), "test");
    let m = MFunctions::new(&scope, &files, "cam/cam.part", &runner);
    let doc = parse_part("cam/cam.part", &files["cam/cam.part"])
        .document
        .unwrap();
    Evaluator {
        units: &Units,
        dynamic: &m,
    }
    .evaluate_env(&doc.inputs, &doc.lets, &BTreeMap::new());
    let asked: Vec<_> = pending
        .borrow()
        .iter()
        .map(|p| p.function.clone())
        .collect();
    assert_eq!(asked, ["home"]);
}
