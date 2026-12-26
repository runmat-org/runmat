#![cfg(not(target_arch = "wasm32"))]
//! A `.m` function built only from elementwise arithmetic, comparisons and pure math
//! builtins is a deterministic value function with certified local suspension, so FEA
//! admits it as a signal generator.

use runmat_core::{ExecutableSource, RunMatSession};

const IMPACT_PULSE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../docs/simulation/examples/cantilever-impact/impactPulse.m"
));

#[test]
fn elementwise_pulse_generator_is_a_deterministic_value_function() {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = ExecutableSource::new("impact-pulse@1", "impactPulse.m", IMPACT_PULSE);
    let unit = futures::executor::block_on(session.compile_executable_unit(source, None))
        .expect("compile impactPulse.m");
    let interface = unit
        .primary_function_interface("impactPulse")
        .expect("impactPulse interface");
    // Signal generators admit MaySuspend only with the compiler's proof that every
    // suspension origin is argument-local numerical work (sin, min and arithmetic here).
    assert!(
        interface.effects.is_deterministic_value_function() && interface.cooperative_suspension,
        "effects {:?}, cooperative_suspension {}",
        interface.effects,
        interface.cooperative_suspension
    );
    assert!(
        interface.capabilities.0.is_empty(),
        "capabilities {:?}",
        interface.capabilities
    );
}

fn load_function(body: &str) -> runmat_core::ExecutableFunctionInterface {
    let source = format!(
        "function force = pulse(time, peak)\narguments\n    time (:,1) double\n    peak (1,1) double\nend\n{body}\nend\n"
    );
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    let source = ExecutableSource::new("pulse@1", "pulse.m", &source);
    futures::executor::block_on(session.compile_executable_unit(source, None))
        .expect("compile pulse.m")
        .primary_function_interface("pulse")
        .expect("pulse interface")
}

/// Ordinary math in a load function has effects that a signal generator admits; randomness,
/// clocks and files don't.
#[test]
fn ordinary_math_is_admitted_in_a_load_function_and_ambient_reads_are_not() {
    for body in [
        "force = peak .* sin(pi .* time).^2;",
        "force = peak .* exp(-time);",
        "force = peak .* interp1([0; 1; 2], [0; 1; 0], time);",
        "force = peak .* cumsum(time);",
        "force = max(peak .* time, 0);",
        "force = peak .* mod(time, 0.5);",
        "force = peak .* (time > 0.1 & time < 0.4);",
    ] {
        let interface = load_function(body);
        assert!(
            interface.effects.is_deterministic_value_function(),
            "{body}: {:?}",
            interface.effects
        );
        assert!(interface.capabilities.0.is_empty(), "{body}");
    }
    for body in [
        "force = peak .* rand(size(time));",
        "force = peak .* time + toc();",
        "force = time + numel(fileread('load.txt'));",
    ] {
        let interface = load_function(body);
        assert!(
            !interface.effects.is_deterministic_value_function(),
            "{body}: {:?}",
            interface.effects
        );
    }
}
