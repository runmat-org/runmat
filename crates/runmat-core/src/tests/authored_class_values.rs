//! Enumeration relations and object-array display for classes defined in
//! class files, through the full executor.
use super::*;

fn run_with_classes(classes: &'static [(&'static str, &'static str)], main: &'static str) {
    run_deep_semantic_test(move || {
        let _serial = cwd_lock();
        let dir = tempfile::TempDir::new().expect("class sources");
        for (name, source) in classes {
            std::fs::write(dir.path().join(format!("{name}.m")), source).expect("class source");
        }
        std::fs::write(dir.path().join("main.m"), main).expect("request source");
        let mut session = RunMatSession::with_options(false, false).expect("session");
        let main = dir.path().join("main.m");
        let outcome = execute_path_request(&mut session, main.to_string_lossy().as_ref())
            .expect("execute request");
        assert!(
            !outcome.has_errors() && outcome.diagnostics.is_empty(),
            "{main:?}\n{:?}",
            outcome.diagnostics
        );
    });
}

const LEVEL: &str = "classdef Level\nenumeration\n    Low, Mid, High\nend\nend\n";
const OTHER: &str = "classdef OtherLevel\nenumeration\n    Low\nend\nend\n";

#[test]
fn enumeration_members_compare_with_eq_and_ne() {
    run_with_classes(
        &[("Level", LEVEL), ("OtherLevel", OTHER)],
        r#"assert(Level.Low == Level.Low);
assert(~(Level.Low == Level.High));
assert(Level.Low ~= Level.High && ~(Level.Mid ~= Level.Mid));
assert(eq(Level.High, Level.High) && ne(Level.High, Level.Low));
e = [Level.Low, Level.High, Level.Low];
assert(isequal(e == Level.Low, [true false true]));
assert(isequal(Level.High ~= e, [true false true]));
assert(isequal(e == [Level.Low, Level.Mid, Level.Low], [true false true]));
assert(Level.Mid == 'Mid' && 'Mid' == Level.Mid && Level.Mid ~= 'Low');
assert(Level.Mid == "Mid" && ~(Level.Mid == "mid"));
assert(isequal(e == {'Low', 'Low', 'High'}, [true false false]));
assert(isequal(e == ["Low"; "High"], [true false true; false true false]));
assert(~(Level.Low == OtherLevel.Low) && Level.Low ~= OtherLevel.Low);
assert(islogical(e == Level.Low));
try
    e == [Level.Low, Level.High];
    error('expected a size mismatch');
catch err
    assert(strcmp(err.identifier, 'RunMat:eq:SizeMismatch'), err.identifier);
end"#,
    );
}

#[test]
fn object_arrays_dispatch_display_to_the_class_method() {
    run_with_classes(
        &[(
            "Item",
            "classdef Item\nproperties\n    V\nend\nmethods\n    function obj = Item(v)\n        obj.V = v;\n    end\n    function disp(obj)\n        fprintf('%d items:', numel(obj));\n        fprintf(' %d', [obj.V]);\n        fprintf('\\n');\n    end\nend\nend\n",
        )],
        r#"items = [Item(1), Item(2)];
assert(isa(items, 'Item') && isequal(size(items), [1 2]));
text = formattedDisplayText(items);
assert(strcmp(text, sprintf('2 items: 1 2\n')), text);
single = formattedDisplayText(Item(7));
assert(strcmp(single, sprintf('1 items: 7\n')), single);"#,
    );
}
