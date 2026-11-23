//! Runtime contract failures and member values across execution mechanisms.
use super::*;

#[test]
fn protected_contract_failures_reach_the_handler_in_both_executors() {
    for (operation, definitions) in [
        ("ones(2, 2) * ones(3, 3)", ""),
        ("reshape(ones(2, 2), 3, 3)", ""),
        ("sqrt(struct('field', 1))", ""),
        ("uninitializedLocal()", "function value = uninitializedLocal()\nif false\nmissing = 1;\nend\nvalue = missing;\nend\n"),
        (
            "uninitializedOperand([1, 2, 3])",
            "function value = uninitializedOperand(input)\nif false\nmissing = 1;\nend\nvalue = (input + [1, 2, 3]) .* missing;\nend\n",
        ),
        (
            "missingOperand([1, 2, 3])",
            "function value = missingOperand(input, missing)\nvalue = (input + [1, 2, 3]) .* missing;\nend\n",
        ),
        (
            "scalarOnly([1, 2])",
            "function value = scalarOnly(value)\narguments\nvalue (1,1) double\nend\nend\n",
        ),
    ] {
        for helper in [false, true] {
            let mut session = RunMatSession::with_options(false, false).expect("session");
            let expression = if helper {
                "failingOperation()"
            } else {
                operation
            };
            let mut source = format!(
                "function caught = protectedContract()\ncaught = false;\ntry\nvalue = {expression};\ncatch err\ncaught = ~isempty(err.identifier);\nend\nend\n"
            );
            if helper {
                source.push_str(&format!(
                    "function value = failingOperation()\nvalue = {operation};\nend\n"
                ));
            }
            source.push_str(definitions);
            let unit = block_on(session.compile_executable_unit(
                ExecutableSource::new("runtime-contract-transfer", "protectedContract.m", source),
                None,
            ))
            .unwrap_or_else(|error| {
                panic!("protected operation must compile: {operation}: {error}")
            });
            for control in [
                InvocationControl::default(),
                InvocationControl::default().force_generic_native(),
            ] {
                let invocation = ProcedureInvocation {
                    target: ProcedureTarget::Function("protectedContract".into()),
                    arguments: crate::ProcedureArguments::Source(Vec::new()),
                    requested_outputs: 1,
                };
                let result = block_on(session.invoke_executable(&unit, invocation, &control))
                    .unwrap_or_else(|error| {
                        panic!("protected operation must reach catch: {operation}: {error}")
                    });
                assert_single_output(&result, runmat_value::Value::Bool(true));
            }
        }
    }
}

#[test]
fn member_inputs_remain_available_to_following_numeric_expressions() {
    for source in [
        "value = struct('samples', [0.1, 0.2, 0.3]); delta = value.samples - [0.1, 0.2, 0.3]; assert(max(abs(delta)) <= 1e-12);",
        "value = struct('samples', single([1, 2, 3])); assert(max(abs(value.samples - single([1, 2, 3]))) == 0);",
        "values = [0.1, 0.2, 0.3]; delta = values([1, 2, 3]) - [0.1, 0.2, 0.3]; assert(max(abs(delta)) <= 1e-12);",
        "transform = @(value) value; delta = transform([0.1, 0.2, 0.3]) - [0.1, 0.2, 0.3]; assert(max(abs(delta)) <= 1e-12);",
    ] {
        let mut session = RunMatSession::with_options(false, false).expect("session");
        let outcome = execute_text_request(&mut session, source)
            .unwrap_or_else(|error| panic!("member input must survive numeric planning: {source}: {error}"));
        assert!(outcome.diagnostics.is_empty(), "member expression diagnostics: {:#?}", outcome.diagnostics);
    }
    let mut session = RunMatSession::with_options(false, false).expect("session");
    let declaration = execute_text_request(&mut session,
        "classdef RuntimeMemberValue\nproperties\nsamples\nend\nmethods\nfunction obj = RuntimeMemberValue(value)\nobj.samples = value;\nend\nend\nend\n")
        .expect("register the ordinary value class");
    assert!(
        declaration.diagnostics.is_empty(),
        "class diagnostics: {:#?}",
        declaration.diagnostics
    );
    let outcome = execute_text_request(&mut session,
        "value = RuntimeMemberValue([0.1, 0.2, 0.3]); assert(max(abs(value.samples - [0.1, 0.2, 0.3])) <= 1e-12);")
        .expect("evaluate an ordinary object property in a numeric expression");
    assert!(
        outcome.diagnostics.is_empty(),
        "object member diagnostics: {:#?}",
        outcome.diagnostics
    );
}

#[test]
fn formatted_display_text_captures_the_authored_disp_method_without_console_or_format_leaks() {
    use runmat_runtime::console::ConsoleStream;
    use runmat_value::Value;

    const CLASS: &str = r#"classdef RuntimeDisplaySample
properties
    amount
end
methods
    function obj = RuntimeDisplaySample(value)
        obj.amount = value;
    end
    function disp(obj)
        if obj.amount < 0
            disp('discard this authored output');
            error('RuntimeDisplaySample:AuthoredFailure', 'authored display failed');
        end
        disp('authored prefix');
        disp(obj.amount);
    end
end
end"#;
    let mut session = RunMatSession::with_options(false, false).expect("session");
    let declaration = execute_text_request(&mut session, CLASS)
        .expect("register selected authored display class");
    assert!(
        declaration.diagnostics.is_empty(),
        "{:?}",
        declaration.diagnostics
    );

    let stdout = |out: &abi::ExecutionOutcome| {
        out.streams
            .iter()
            .filter(|entry| entry.stream == ConsoleStream::Stdout)
            .map(|entry| entry.text.as_str())
            .collect::<String>()
    };
    let direct = execute_text_request(
        &mut session,
        "format('bank'); sample = RuntimeDisplaySample(12.5); disp(sample);",
    )
    .expect("normal disp dispatch");
    assert!(direct.diagnostics.is_empty(), "{:?}", direct.diagnostics);
    assert_eq!(stdout(&direct), "authored prefix\n12.50\n");

    let captured = execute_text_request(
        &mut session,
        r#"format long;
captured = formattedDisplayText(sample, 'NumericFormat', 'bank');
assert(strcmp(captured, sprintf('authored prefix\n12.50\n')));
named = formattedDisplayText(sample, NumericFormat='bank', LineSpacing="compact");
assert(isequal(named, captured));
caught = false;
try
    missing = formattedDisplayText(RuntimeDisplaySample(-1));
catch failure
    caught = strcmp(failure.identifier, 'RuntimeDisplaySample:AuthoredFailure');
end
assert(caught);
disp(12.5);"#,
    )
    .expect("capture selected authored disp");
    assert!(
        captured.diagnostics.is_empty(),
        "{:?}",
        captured.diagnostics
    );
    let ordinary = execute_text_request(&mut session, "format long; disp(12.5);")
        .expect("ordinary format after authored capture");
    assert_eq!(stdout(&captured), stdout(&ordinary));

    // disp(X) on a class array calls the class's disp once with the array;
    // formattedDisplayText captures the same text. Numeric 0/1 option values
    // are accepted as documented.
    const ARRAY_CLASS: &str = r#"classdef RuntimeDisplayArraySample
properties
    value
end
methods
    function obj = RuntimeDisplayArraySample(value)
        if nargin > 0
            obj.value = value;
        end
    end
    function disp(obj)
        fprintf('authored array of %d\n', numel(obj));
    end
end
end"#;
    let array_declaration = execute_text_request(&mut session, ARRAY_CLASS)
        .expect("register authored array display class");
    assert!(
        array_declaration.diagnostics.is_empty(),
        "{:?}",
        array_declaration.diagnostics
    );
    let array_direct = execute_text_request(
        &mut session,
        "items = [RuntimeDisplayArraySample(1), RuntimeDisplayArraySample(2)]; disp(items);",
    )
    .expect("authored array disp");
    assert_eq!(stdout(&array_direct), "authored array of 2\n");
    let array_captured = execute_text_request(
        &mut session,
        r#"text = formattedDisplayText(items, SuppressMarkup=1, UseTrueFalseForLogical=0);
assert(strcmp(text, sprintf('authored array of 2\n')));"#,
    )
    .expect("capture authored array disp");
    assert!(
        array_captured.diagnostics.is_empty(),
        "{:?}",
        array_captured.diagnostics
    );
    assert_eq!(stdout(&array_captured), "");
    drop((array_captured, array_direct, array_declaration));
    drop((ordinary, captured, direct, declaration, session));

    // The interactive class above can use ordinary named dispatch. A
    // separately compiled companion supplies the exact leased receiver and
    // bound method required by a finite executable invocation.
    run_deep_semantic_test(|| {
        with_filesystem_and_gc(|| {
            use runmat_runtime::context::{
                host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
                RuntimeParallelService,
            };

            struct Allocation(ManagedHostEffectLedger);
            impl RuntimeParallelService for Allocation {
                fn supports(&self, _: ParallelCapability) -> bool {
                    false
                }

                fn placement_resources(&self) -> RuntimeParallelResources {
                    let snapshot = self.0.snapshot();
                    RuntimeParallelResources {
                        memory_available_bytes: Some(snapshot.free_bytes()),
                        epoch: snapshot.epoch,
                        ..Default::default()
                    }
                }

                fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
                    Some(self.0.clone())
                }
            }

            let directory = tempfile::TempDir::new().expect("selected companion directory");
            std::fs::write(directory.path().join("RuntimeDisplaySample.m"), CLASS)
                .expect("install exact authored display companion");
            let driver = "function [sample, text] = selectDisplay(sample)\n if nargin == 0\n sample = RuntimeDisplaySample(12.5);\n text = \"\";\n else\n text = formattedDisplayText(sample, NumericFormat='bank', LineSpacing=\"compact\");\n end\nend\n";
            let source = directory.path().join("selectDisplay.m");
            std::fs::write(&source, driver).expect("write selected display driver");
            let _cwd = push_cwd(directory.path());
            let mut session = RunMatSession::with_options(false, false).expect("finite session");
            let unit = block_on(session.compile_executable_unit(
                ExecutableSource::frozen(
                    "selected-display@1",
                    "selectDisplay.m",
                    source.to_string_lossy(),
                    driver,
                ),
                None,
            ))
            .expect("compile exact selected display product");
            let control = InvocationControl::default();
            let mut construct = crate::ProcedureInvocation::function("selectDisplay", Vec::new());
            construct.requested_outputs = 2;
            let constructed = block_on(session.invoke_executable(&unit, construct, &control))
                .expect("issue the exact authored object before finite execution");
            let [sample @ Value::Object(object), Value::String(_)] = constructed.as_slice() else {
                panic!("expected selected scalar display object")
            };
            assert!(object.selected_class().is_some());

            let mut ordinary =
                crate::ProcedureInvocation::function("selectDisplay", vec![sample.clone()]);
            ordinary.requested_outputs = 2;
            let output = block_on(session.invoke_executable(&unit, ordinary, &control))
                .expect("ordinary capture must reopen the escaped receiver's exact definition");
            let [_, Value::String(text)] = output.as_slice() else {
                panic!("expected captured scalar text")
            };
            assert_eq!(text.as_str(), Some("authored prefix\n12.50\n"));
            drop(output);

            let ledger = ManagedHostEffectLedger::new(64 * 1024 * 1024);
            session.install_parallel_service(std::rc::Rc::new(Allocation(ledger.clone())));
            let mut capture =
                crate::ProcedureInvocation::function("selectDisplay", vec![sample.clone()]);
            capture.requested_outputs = 2;
            let captured = block_on(session.invoke_executable(&unit, capture, &control))
                .expect("capture one exact authored disp under the original finite grant");
            let [_, Value::String(text)] = captured.as_slice() else {
                panic!("expected captured scalar text")
            };
            assert_eq!(text.as_str(), Some("authored prefix\n12.50\n"));
            assert!(text.has_retained_claim());
            let snapshot = ledger.snapshot();
            assert!(snapshot.peak_claimed_bytes > 0);
            assert!(snapshot.peak_claimed_bytes <= snapshot.peak_reserved_bytes);
            assert!(snapshot.peak_reserved_bytes <= snapshot.capacity_bytes);
        })
    });
}
