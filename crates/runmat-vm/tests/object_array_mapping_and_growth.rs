//! arrayfun over object arrays and indexed growth of object arrays, as in
//! MATLAB R2026a.
#[path = "support/mod.rs"]
mod test_helpers;

use test_helpers::execute_source;

const VALUE_CLASS: &str = "classdef GrowPoint; properties; X = 7; end; methods; function obj = GrowPoint(x); if nargin > 0; obj.X = x; end; end; end; end; ";
const HANDLE_CLASS: &str = "classdef GrowHandle < handle; properties; X = 5; end; methods; function obj = GrowHandle(x); if nargin > 0; obj.X = x; end; end; end; end; ";

fn run(classes: &str, body: &str) {
    execute_source(&format!("{classes}{body}")).unwrap();
}

#[test]
fn arrayfun_calls_the_function_on_each_value_object() {
    run(
        VALUE_CLASS,
        "p = [GrowPoint(1), GrowPoint(2), GrowPoint(3)]; x = arrayfun(@(o) o.X, p); assert(isequal(x, [1 2 3])); c = arrayfun(@(o) GrowPoint(o.X * 10), p, 'UniformOutput', false); assert(iscell(c)); assert(isequal(size(c), [1 3])); assert(isa(c{2}, 'GrowPoint')); assert(c{3}.X == 30); s = arrayfun(@(o) o.X, GrowPoint(4)); assert(s == 4); e = arrayfun(@(o) o.X, p([])); assert(isempty(e)); m = [GrowPoint(1), GrowPoint(2); GrowPoint(3), GrowPoint(4)]; assert(isequal(arrayfun(@(o) o.X, m), [1 2; 3 4])); assert(isequal(arrayfun(@(o, k) o.X + k, p, [10 20 30]), [11 22 33]));",
    );
}

#[test]
fn arrayfun_maps_struct_fields_and_reassembles_nonuniform_outputs() {
    run(
        "",
        r#"
        one = struct('x', 1);
        assert(isempty(one(false)));
        assert(isequal(one(true), one));
        a = [one, struct('x', 2); struct('x', 3), struct('x', 4)];
        assert(isequal(arrayfun(@(s) s.x, a), [1 2; 3 4]));
        assert(isequal(arrayfun(@(x) struct("x",x), [1 2;3 4]), a));
        assert(isequal(arrayfun(@(s) {s.x}, a), {1 2;3 4}));
        assert(isequal(arrayfun(@(s) string(s.x), a), ["1" "2";"3" "4"]));
        rejected = false;
        try
            invalid = arrayfun(@(s) {s.x,s.x}, a);
        catch
            rejected = true;
        end
        assert(rejected);
        parts = arrayfun(@(s) s, a, 'UniformOutput', false);
        assert(parts{1,2}.x == 2 && parts{2,1}.x == 3);
        assert(isequal(cell2mat({a(1,1),a(1,2);a(2,1),a(2,2)}), a));
        assert(isequal(cell2mat(parts), a));
        assert(isequal(cell2mat({a(:,1); one}), [a(:,1); one]));
    "#,
    );
}

#[test]
fn arrayfun_calls_the_function_on_each_handle_object() {
    run(
        HANDLE_CLASS,
        "h = [GrowHandle(1), GrowHandle(2)]; r = arrayfun(@(o) bump(o), h); assert(isequal(r, [101 102])); assert(isequal([h.X], [101 102])); assert(isequal(arrayfun(@(o) o.X, h), [101 102])); same = arrayfun(@(o) o == h(2), h); assert(isequal(same, [false true])); function y = bump(o); o.X = o.X + 100; y = o.X; end",
    );
}

#[test]
fn arrayfun_calls_the_function_on_each_built_in_class_object() {
    run(
        "",
        "p = buildplan; p(\"alpha\") = matlab.buildtool.Task; p(\"beta\") = matlab.buildtool.Task; names = arrayfun(@(t) string(t.Name), p.Tasks, 'UniformOutput', false); assert(isequal(sort(string(names)), [\"alpha\" \"beta\"])); c = arrayfun(@(t) class(t), p.Tasks, 'UniformOutput', false); assert(all(strcmp(c, 'matlab.buildtool.Task')));",
    );
}

#[test]
fn arrayfun_error_handler_receives_the_failed_object() {
    run(
        VALUE_CLASS,
        "p = [GrowPoint(1), GrowPoint(-1), GrowPoint(3)]; x = arrayfun(@(o) checked(o), p, 'ErrorHandler', @(err, o) -o.X); assert(isequal(x, [1 1 3])); function y = checked(o); if o.X < 0; error('grow:negative', 'negative'); end; y = o.X; end;",
    );
}

#[test]
fn arrayfun_returns_one_array_per_requested_output() {
    run(
        VALUE_CLASS,
        "[lo, hi] = arrayfun(@(x) deal(x - 1, x + 1), [1 2 3]); assert(isequal(lo, [0 1 2])); assert(isequal(hi, [2 3 4])); p = [GrowPoint(1), GrowPoint(2)]; [a, b] = arrayfun(@(o) deal(o.X, GrowPoint(o.X * 2)), p, 'UniformOutput', false); assert(isequal(a, {1, 2})); assert(isa(b{2}, 'GrowPoint') && b{2}.X == 4); [e1, e2] = arrayfun(@(x) deal(x, x), zeros(1, 0)); assert(isequal(size(e1), [1 0]) && isequal(size(e2), [1 0])); [u, v] = arrayfun(@(x) fail_two(x), [1 2], 'ErrorHandler', @(err, x) deal(-x, -2 * x)); assert(isequal(u, [-1 -2])); assert(isequal(v, [-2 -4])); [c1, c2] = cellfun(@(x) deal(x, 2 * x), {1, 2}); assert(isequal(c2, [2 4])); function [a, b] = fail_two(x); error('grow:fail', 'fail %d', x); end",
    );
}

#[test]
fn indexed_assignment_to_an_undefined_variable_creates_an_object_array() {
    run(
        VALUE_CLASS,
        "p(1) = GrowPoint(3); assert(isa(p, 'GrowPoint')); assert(isequal(size(p), [1 1])); assert(p.X == 3); q = []; q(1) = GrowPoint(4); assert(isa(q, 'GrowPoint') && q.X == 4); r(1:2) = GrowPoint(6); assert(isequal(size(r), [1 2])); assert(isequal([r.X], [6 6]));",
    );
}

#[test]
fn growth_past_unassigned_slots_fills_them_with_default_value_objects() {
    run(
        VALUE_CLASS,
        "w(3) = GrowPoint(4); assert(isequal(size(w), [1 3])); assert(isequal([w.X], [7 7 4])); q = [GrowPoint(1), GrowPoint(2)]; q(4) = GrowPoint(9); assert(isequal([q.X], [1 2 7 9])); q(5) = GrowPoint(10); assert(isequal(size(q), [1 5])); m = GrowPoint(1); m(2, 2) = GrowPoint(8); assert(isequal(size(m), [2 2])); assert(isequal([m.X], [1 7 7 8])); z(2, 3) = GrowPoint(2); assert(isequal(size(z), [2 3])); assert(z(1, 1).X == 7);",
    );
}

#[test]
fn growth_past_unassigned_slots_gives_each_handle_slot_its_own_default_object() {
    run(
        HANDLE_CLASS,
        "h(3) = GrowHandle(4); assert(isequal(size(h), [1 3])); assert(isequal([h.X], [5 5 4])); assert(h(1) ~= h(2)); h(1).X = 9; assert(h(2).X == 5); g = GrowHandle(1); g(3) = GrowHandle(2); assert(isequal([g.X], [1 5 2]));",
    );
}

#[test]
fn growth_past_unassigned_slots_reports_the_constructor_error() {
    run(
        "classdef GrowNeedsArg; properties; X = 0; end; methods; function obj = GrowNeedsArg(x); obj.X = x + 0; end; end; end; ",
        "a = GrowNeedsArg(1); a(2) = GrowNeedsArg(2); assert(isequal([a.X], [1 2])); failed = false; try; a(4) = GrowNeedsArg(4); catch; failed = true; end; assert(failed); assert(numel(a) == 2);",
    );
}
