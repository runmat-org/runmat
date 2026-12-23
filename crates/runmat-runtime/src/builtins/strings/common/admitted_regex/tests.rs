use super::*;

fn compile_managed(
    estimate: usize,
    expression: &str,
    plans: &mut Vec<u64>,
) -> BuiltinResult<AdmittedRegex> {
    RegexAdmission::begin(
        estimate,
        true,
        |plan: HostAllocationPlan| {
            plans.push(plan.scratch_peak_bytes());
            Ok(None)
        },
        |error| crate::build_runtime_error(format!("{error:?}")).build(),
    )?
    .compile(expression, false, |error| {
        crate::build_runtime_error(error.to_string()).build()
    })
}

#[test]
fn finite_compilation_admits_one_peak_for_small_expressions() {
    let mut plans = Vec::new();
    let expression = r"(Height|Width)_\d+";
    let regex = compile_managed(expression.len(), expression, &mut plans).expect("compiles");
    assert!(regex.regex().is_match("Width_12"));
    assert_eq!(
        plans,
        [scratch_peak_bytes(INITIAL_LIMIT, expression.len()).unwrap()]
    );
}

#[test]
fn finite_compilation_readmits_expanded_expression_text() {
    let mut plans = Vec::new();
    let expanded = "x".repeat(300);
    let regex = compile_managed(4, &expanded, &mut plans).expect("compiles");
    assert!(regex.regex().is_match(&expanded));
    assert_eq!(
        plans,
        [
            scratch_peak_bytes(INITIAL_LIMIT, 4).unwrap(),
            scratch_peak_bytes(INITIAL_LIMIT, 300).unwrap()
        ]
    );
}

#[test]
fn finite_compilation_grows_the_admitted_limit_for_large_automata() {
    let mut plans = Vec::new();
    let regex = compile_managed(7, r"\w{200}", &mut plans).expect("compiles");
    assert!(plans.len() > 1, "{plans:?}");
    assert!(plans.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(regex.regex().is_match(&"a".repeat(200)));
}

#[test]
fn finite_compilation_reports_the_engine_ceiling() {
    let mut plans = Vec::new();
    let error = compile_managed(10, r"\w{100000}", &mut plans)
        .err()
        .expect("too large");
    assert!(error.to_string().contains("exceeds size limit"), "{error}");
    assert_eq!(
        plans.last().copied(),
        Some(scratch_peak_bytes(MAX_LIMIT, 10).unwrap())
    );
}

#[test]
fn unbounded_compilation_admits_nothing() {
    let mut admitted = 0;
    let regex = RegexAdmission::begin(
        2,
        false,
        |_| {
            admitted += 1;
            Ok(None)
        },
        |error| crate::build_runtime_error(format!("{error:?}")).build(),
    )
    .unwrap()
    .compile(r"\w{200}", false, |error| {
        crate::build_runtime_error(error.to_string()).build()
    })
    .unwrap();
    assert!(regex.regex().is_match(&"b".repeat(200)));
    assert_eq!(admitted, 0);
}

#[test]
fn finite_admission_denial_stops_compilation() {
    let error = RegexAdmission::begin(
        2,
        true,
        |_| Err(crate::build_runtime_error("denied").build()),
        |error| crate::build_runtime_error(format!("{error:?}")).build(),
    )
    .err()
    .expect("denied");
    assert_eq!(error.to_string(), "denied");
}
