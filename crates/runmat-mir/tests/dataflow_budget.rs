use runmat_mir::{analysis::analyze_assembly, lowering::lower_assembly};
use runmat_types::{ValueFact, ValueKindFact};

fn output_fact(source: &str) -> ValueFact {
    let ast = runmat_parser::parse(source).expect("fixture parses");
    let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty()).expect("HIR lowers");
    let mir = lower_assembly(&hir.assembly).expect("MIR lowers");
    let function = *mir
        .functions
        .iter()
        .find(|(_, metadata)| metadata.name.0 == "pick")
        .expect("fixture function")
        .0;
    analyze_assembly(&mir)
        .function_for_local(function)
        .expect("function analysis")
        .outputs[0]
        .clone()
}

/// A loop whose facts need about `length` passes to reach a fixed point.
fn copy_chain_loop(length: usize) -> String {
    let init: String = (1..=length).map(|k| format!("v{k} = 1; ")).collect();
    let copies: String = (2..=length)
        .rev()
        .map(|k| format!("v{k} = v{}; ", k - 1))
        .collect();
    format!("{init}\nwhile n > 0\n {copies} v1 = 'a'; n = n - 1;\nend\n")
}

#[test]
fn a_slow_loop_in_one_arm_does_not_drop_the_other_arm_at_the_join() {
    for length in [63, 64, 65, 80] {
        let slow = copy_chain_loop(length);
        let short = copy_chain_loop(2);
        for (first, second) in [("'x'", "1"), ("1", "'x'")] {
            let program = |then_loop: &str, else_loop: &str| {
                format!(
                    "function out = pick(c, n)\nif c\n{then_loop} out = {first};\nelse\n{else_loop} out = {second};\nend\nend"
                )
            };
            let expected = output_fact(&program("", &short));
            assert_eq!(output_fact(&program("", &slow)), expected, "else {length}");
            let expected = output_fact(&program(&short, ""));
            assert_eq!(output_fact(&program(&slow, "")), expected, "then {length}");
        }
    }
}

#[test]
fn a_slow_loop_keeps_facts_that_arrive_late_from_an_earlier_loop() {
    for length in [2, 63, 64, 65, 80] {
        let program = format!(
            "function out = pick(m, n)\nx = 1;\nwhile m > 0\n x = 'a'; m = m - 1;\nend\n{} out = x;\nend",
            copy_chain_loop(length)
        );
        assert_eq!(
            output_fact(&program).kind,
            ValueKindFact::Unknown,
            "length {length}"
        );
    }
}

#[test]
fn facts_that_grow_in_a_loop_reach_a_fixed_point() {
    let program = "function out = pick(n)\nc = {1}; x = 1;\nwhile n > 0\n c = {c}; x = c; n = n - 1;\nend\nout = x;\nend";
    assert_eq!(output_fact(program).kind, ValueKindFact::Unknown);
}
