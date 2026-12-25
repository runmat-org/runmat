//! Design values that run other programs: refused until the person allows them for the project,
//! with ordinary programs of this computer.
#![cfg(all(feature = "m-values", unix))]

use runmat_cad::value::m_functions::MRunner;
use runmat_design_tools::inspect::m_values::{
    with_outside_code_host, OutsideCode, OutsideCodeHost, OutsideCodeKind, OutsideCodeUse,
    SessionRunner, ValueError,
};
use runmat_filesystem::SandboxFsProvider;
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const SEVEN: &str = "[~, text] = system('echo 7');\nv = str2double(text);";
const LAST_SENTENCE: &str = "Allow Python and external programs for this project to continue.";

struct Project(PathBuf);

impl Drop for Project {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl Project {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let place = std::env::temp_dir().canonicalize().unwrap().join(format!(
            "runmat-programs-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(place.join("cam")).unwrap();
        std::fs::write(place.join("runmat.toml"), "").unwrap();
        Self(place)
    }
    /// With links resolved, as a host is asked about it.
    fn root(&self) -> PathBuf {
        self.0.clone()
    }
    /// `cam/lift.m` with `body`, as a part in `cam` calls it.
    fn sources(&self, body: &str) -> Vec<(String, String)> {
        let text = format!("function v = lift()\n{body}\nend\n");
        let file = self.root().join("cam/lift.m");
        std::fs::write(&file, &text).unwrap();
        vec![(file.to_string_lossy().into_owned(), text)]
    }
    fn value(&self, body: &str) -> Result<Vec<f64>, String> {
        SessionRunner::default().call(&self.sources(body), "lift", &[])
    }
    fn allowed(&self, body: &str) -> Result<Vec<f64>, ValueError> {
        SessionRunner::default()
            .with_outside_code(OutsideCode::Allowed)
            .call_until(&self.sources(body), "lift", &[], &|| false)
    }
}

/// A person who gives `answer` after `thinks`, and what they were asked.
struct Person {
    answer: OutsideCode,
    thinks: Duration,
    asked: RefCell<Vec<(PathBuf, OutsideCodeUse)>>,
}

impl Person {
    fn who_says(answer: OutsideCode) -> Rc<Self> {
        Rc::new(Self {
            answer,
            thinks: Duration::ZERO,
            asked: RefCell::default(),
        })
    }
}

impl OutsideCodeHost for Person {
    fn decision(&self, project: &Path) -> OutsideCode {
        if self.asked.borrow().iter().any(|(held, _)| held == project) {
            self.answer
        } else {
            OutsideCode::Ask
        }
    }
    fn refused(&self, project: &Path, used: &OutsideCodeUse) -> OutsideCode {
        std::thread::sleep(self.thinks);
        self.asked
            .borrow_mut()
            .push((project.to_owned(), used.clone()));
        self.answer
    }
}

#[test]
fn without_a_host_programs_are_refused() {
    let error = Project::new().value(SEVEN).unwrap_err();
    assert!(error.contains("'system' runs another program"), "{error}");
    assert!(!error.contains(LAST_SENTENCE), "{error}");
}

#[test]
fn the_question_names_the_call_and_yes_runs_it() {
    let project = Project::new();
    let person = Person::who_says(OutsideCode::Allowed);
    let values = with_outside_code_host(person.clone(), || {
        [project.value(SEVEN), project.value(SEVEN)]
    });
    assert_eq!(values, [Ok(vec![7.0]), Ok(vec![7.0])]);
    let used = OutsideCodeUse {
        kind: OutsideCodeKind::Program,
        function: "system".into(),
        file: Some(project.root().join("cam/lift.m").to_string_lossy().into()),
        line: Some(2),
    };
    assert_eq!(*person.asked.borrow(), [(project.root(), used)]);
}

/// Calls that no builtin makes: a name of Python, Java or a native library's interface, and a MEX
/// file beside the function.
#[test]
fn a_call_by_name_is_refused_with_its_kind_and_place() {
    let project = Project::new();
    for extension in ["mexa64", "mexmaca64", "mexmaci64"] {
        std::fs::write(
            project
                .root()
                .join("cam/times_two")
                .with_extension(extension),
            "",
        )
        .unwrap();
    }
    for (call, kind, function, needs) in [
        (
            "py.math.sqrt(16)",
            OutsideCodeKind::Python,
            "py.math.sqrt",
            "uses Python",
        ),
        (
            "java.lang.Math.abs(-4)",
            OutsideCodeKind::Java,
            "java.lang.Math.abs",
            "uses Java",
        ),
        (
            "clib.gears.pitch(4)",
            OutsideCodeKind::NativeLibrary,
            "clib.gears.pitch",
            "uses a native library",
        ),
        (
            "times_two(2)",
            OutsideCodeKind::Mex,
            "times_two",
            "uses a compiled MEX file",
        ),
    ] {
        let person = Person::who_says(OutsideCode::Ask);
        let error = with_outside_code_host(person.clone(), || {
            project.value(&format!("v = double({call});")).unwrap_err()
        });
        assert!(error.contains(needs), "{call} -> {error}");
        assert!(error.contains("lift.m:2: "), "{call} -> {error}");
        assert!(error.ends_with(LAST_SENTENCE), "{call} -> {error}");
        let asked = person.asked.borrow();
        assert_eq!(
            (asked[0].1.kind, asked[0].1.function.as_str()),
            (kind, function)
        );
        // Where nobody can allow it, the same call is refused without a question.
        let error = project.value(&format!("v = double({call});")).unwrap_err();
        assert!(error.contains(&format!("'{function}' runs ")), "{error}");
        assert!(!error.contains(LAST_SENTENCE), "{error}");
    }
}

#[test]
fn a_no_is_kept_for_the_run_and_says_how_to_go_on() {
    let project = Project::new();
    // This host would ask again for every value.
    let person = Person::who_says(OutsideCode::Ask);
    with_outside_code_host(person.clone(), || {
        for _ in 0..3 {
            let error = project.value(SEVEN).unwrap_err();
            assert!(
                error.contains("lift.m:2: This design uses an external program to compute 'lift'."),
                "{error}"
            );
            assert!(error.ends_with(LAST_SENTENCE), "{error}");
        }
    });
    assert_eq!(person.asked.borrow().len(), 1);
}

#[test]
fn each_project_has_its_own_question() {
    let (one, other) = (Project::new(), Project::new());
    let person = Person::who_says(OutsideCode::Allowed);
    with_outside_code_host(person.clone(), || {
        one.value(SEVEN).unwrap();
        other.value(SEVEN).unwrap();
    });
    let asked: Vec<_> = person.asked.borrow().iter().map(|a| a.0.clone()).collect();
    assert_eq!(asked, [one.root(), other.root()]);
}

#[test]
fn a_value_that_returned_a_number_asks_nothing() {
    let project = Project::new();
    let person = Person::who_says(OutsideCode::Allowed);
    let value = with_outside_code_host(person.clone(), || {
        project.value("try\nsystem('true');\nv = 1;\ncatch\nv = 6;\nend")
    });
    assert_eq!(value, Ok(vec![6.0]));
    assert!(person.asked.borrow().is_empty());
}

#[test]
fn a_refusal_the_function_caught_is_still_reported() {
    let sources = Project::new().sources(
        "try\nsystem('true');\ncatch\nend\ntry\nx = pyrun('x = 1', 'x');\ncatch\nend\nerror('no lift');",
    );
    let error = SessionRunner::default()
        .with_outside_code(OutsideCode::Never)
        .call_until(&sources, "lift", &[], &|| false)
        .unwrap_err();
    assert!(error.message.contains("no lift"), "{error}");
    let used = error.outside.expect("the first refusal");
    assert_eq!((used.kind, used.line), (OutsideCodeKind::Program, Some(3)));
}

/// The question comes also when the call is made through another one.
#[test]
fn a_call_inside_cellfun_feval_or_eval_is_reported() {
    let project = Project::new();
    for body in [
        "v = cellfun(@(c) system(c), {'true'});",
        "v = feval('system', 'true');",
        "v = eval('system(''true'')');",
    ] {
        let person = Person::who_says(OutsideCode::Allowed);
        let value = with_outside_code_host(person.clone(), || project.value(body));
        assert_eq!(value, Ok(vec![0.0]), "{body}");
        assert_eq!(person.asked.borrow().len(), 1, "{body}");
    }
}

#[test]
fn waiting_for_the_answer_does_not_use_up_the_values_time() {
    let project = Project::new();
    let person = Rc::new(Person {
        answer: OutsideCode::Allowed,
        thinks: Duration::from_secs(6),
        asked: RefCell::default(),
    });
    let sources = project.sources(SEVEN);
    let runner = SessionRunner::default().with_time_limit(Duration::from_secs(5));
    let value = with_outside_code_host(person, || runner.call(&sources, "lift", &[]));
    assert_eq!(value, Ok(vec![7.0]));
}

/// The permission is for programs. What `.m` code does itself stays refused.
#[test]
fn files_secrets_and_the_network_stay_refused_where_programs_are_allowed() {
    let project = Project::new();
    assert_eq!(project.allowed(SEVEN), Ok(vec![7.0]));
    for (statement, says) in [
        ("writematrix(1, 'out.csv');", "can change files"),
        ("x = getSecret('x');", "uses stored secrets"),
        ("x = webread('http://127.0.0.1:9/');", "uses the network"),
        ("x = getenv('HOME');", "depends on the computer"),
        ("mex('times_two.c');", "uses compiled code"),
    ] {
        let error = project
            .allowed(&format!("{statement}\nv = 1;"))
            .expect_err(statement);
        assert!(error.message.contains(says), "{statement} -> {error}");
        assert_eq!(error.outside, None, "{statement}");
    }
}

#[test]
fn a_program_starts_in_the_project_with_the_persons_environment() {
    let project = Project::new();
    std::fs::write(project.root().join("lift.txt"), "4\n").unwrap();
    let body = "[~, text] = system('test -n \"$PATH\" && cat lift.txt');\nv = str2double(text);";
    assert_eq!(project.allowed(body), Ok(vec![4.0]));
    // The same project as the desktop app opens it: its folder is `/`.
    let text = project.sources(body).remove(0).1;
    let files = Arc::new(SandboxFsProvider::new(project.root()).unwrap());
    let value = SessionRunner::for_project(files, "/".into())
        .in_folder(project.root(), true)
        .with_outside_code(OutsideCode::Allowed)
        .call_until(&[("/cam/lift.m".into(), text)], "lift", &[], &|| false);
    assert_eq!(value, Ok(vec![4.0]));
}

#[test]
fn stopping_a_value_ends_the_program_it_waits_for() {
    let project = Project::new();
    let sources = project.sources("system('echo $$ > running; exec sleep 60');\nv = 1;");
    let running = project.root().join("running");
    let begun = Instant::now();
    let error = SessionRunner::default()
        .with_outside_code(OutsideCode::Allowed)
        .call_until(&sources, "lift", &[], &|| {
            std::fs::read_to_string(&running).is_ok_and(|text| text.ends_with('\n'))
        })
        .unwrap_err();
    assert_eq!(error.message, "stopped");
    assert!(begun.elapsed() < Duration::from_secs(30));
    let program = std::fs::read_to_string(&running).unwrap();
    let ended = || {
        let state = std::process::Command::new("ps")
            .args(["-o", "stat=", "-p", program.trim()])
            .output()
            .unwrap();
        let state = String::from_utf8_lossy(&state.stdout).trim().to_owned();
        state.is_empty() || state.starts_with('Z')
    };
    let wait = Instant::now();
    while !ended() && wait.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(ended(), "the program still runs");
}
