use super::*;
use crate::execution::RootedValues;
use runmat_types::AuthoredCallLayout;
use runmat_value::{CellArray, CharArray};

#[test]
fn authored_cell_skip_differs_from_positional_task_args_and_legacy() {
    let values = || {
        RootedValues::new(vec![
            // The method has already validated the receiver.
            Value::Num(0.),
            Value::String("Skip".into()),
            Value::Cell(
                CellArray::new(vec![Value::CharArray(CharArray::new_row("a"))], 1, 1).unwrap(),
            ),
        ])
        .unwrap()
    };
    let runtime = RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    let named = AuthoredCallLayout::from_syntax([true]);
    let arguments = crate::call::RootedFunctionArguments::ordinary(values())
        .with_authored_arguments(named.expand(&[1, 1]).unwrap(), 1, None)
        .unwrap();
    let builtins = BuiltinArguments::new(arguments);
    let (tasks, options) = parse(&builtins.fork(), &runtime).unwrap();
    assert!(tasks.is_empty());
    assert_eq!(options.skip, ["a"]);
    assert!(options.task_arguments.is_none());
    assert!(builtins
        .range(1..)
        .unwrap()
        .authored_arguments()
        .unwrap()
        .is_some());
    assert!(builtins.range(2..).unwrap().authored_arguments().is_err());

    let positional = AuthoredCallLayout::from_syntax([false, false, false]);
    let arguments = crate::call::RootedFunctionArguments::ordinary(values())
        .with_authored_arguments(positional.expand(&[1, 1, 1]).unwrap(), 0, None)
        .unwrap();
    let (tasks, options) = parse(&arguments.into(), &runtime).unwrap();
    assert_eq!(tasks, ["Skip"]);
    assert!(options.skip.is_empty());
    assert_eq!(options.task_arguments.unwrap().task_count(), 1);

    let with_options = AuthoredCallLayout::from_syntax([false, false, false, true]);
    let values_with_options = RootedValues::new(vec![
        Value::Num(0.),
        Value::string("compile"),
        Value::Cell(CellArray::new(vec![Value::Num(7.)], 1, 1).unwrap()),
        Value::string("Skip"),
        Value::Cell(
            CellArray::new(vec![Value::CharArray(CharArray::new_row("check"))], 1, 1).unwrap(),
        ),
    ])
    .unwrap();
    let arguments = crate::call::RootedFunctionArguments::ordinary(values_with_options)
        .with_authored_arguments(with_options.expand(&[1; 5]).unwrap(), 0, None)
        .unwrap();
    let (tasks, options) = parse(&arguments.into(), &runtime).unwrap();
    assert_eq!(tasks, ["compile"]);
    assert_eq!(options.skip, ["check"]);
    assert_eq!(options.task_arguments.unwrap().task_count(), 1);

    let error = parse(&values().into(), &runtime)
        .err()
        .expect("legacy input is ambiguous");
    assert_eq!(
        error.identifier.as_deref(),
        Some("RunMat:buildplan:AmbiguousRunOptions")
    );
}
