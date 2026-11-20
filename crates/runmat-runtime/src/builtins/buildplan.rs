use crate::{
    build_runtime_error, call::BuiltinArguments, context::RuntimeContext, execution::RootedValue,
    BuiltinResult,
};
use runmat_value::Value;

use crate::object::indexing::{
    parse_standard_substruct_with_context, ObjectIndexComponent, ObjectIndexKind,
    ObjectIndexSelector, ObjectSubscript, ObjectSubscriptPath,
};
use crate::object::protocol::{self, ObjectAccessContext, SubscriptReadRequest};

#[runmat_macros::runtime_builtin(
    name = "buildplan",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
fn buildplan_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    if arguments.is_empty() {
        return Err(error(
            "RunMat:buildplan:EmptyPlanUnavailable",
            "building an empty editable Plan is not supported",
        ));
    }
    if arguments.len() != 1 || !matches!(arguments.first(), Some(Value::Cell(_))) {
        return Err(error(
            "RunMat:buildplan:InvalidInput",
            "buildplan expects a cell vector of local BuildFile function handles",
        ));
    }
    let context = runtime.as_ref().ok_or_else(required)?;
    let program = context
        .service_ports()
        .require_program("buildplan")
        .map_err(|_| required())?;
    program.author_build_plan(context, arguments.first().expect("validated one argument"))
}

fn required() -> crate::RuntimeError {
    error(
        "RunMat:buildplan:BuildFileRequired",
        "buildplan requires an active selected BuildFile",
    )
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.Plan.subsref",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
async fn plan_subsref(
    runtime: Option<RuntimeContext>,
    plan: Value,
    subscripts: Value,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref().ok_or_else(required)?;
    crate::context::validate_plan_index_receiver(runtime, &plan)?;
    let path = parse_standard_substruct_with_context(Some(runtime), &subscripts)?;
    protocol::execute_owned_subsref_in_context(
        runtime,
        plan,
        path,
        |plan, step| read_plan_first(runtime, plan, step),
        None,
    )
    .await
}

async fn read_plan_first(
    runtime: &RuntimeContext,
    plan: Value,
    step: ObjectSubscript,
) -> BuiltinResult<RootedValue> {
    match step.kind() {
        ObjectIndexKind::Member => {
            let member = ObjectSubscriptPath::single_in_context(Some(runtime), step)?;
            let request = SubscriptReadRequest::require_single(ObjectAccessContext::default());
            protocol::read_builtin_subscript_path(Some(runtime), plan, member, request)
                .await?
                .try_into_single()
        }
        ObjectIndexKind::Paren => {
            let name = plan_key(&step)?;
            crate::context::plan_named_task(runtime, &plan, name)
        }
        ObjectIndexKind::Brace => Err(invalid_key()),
    }
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.Plan.subsasgn",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
async fn plan_subsasgn(
    runtime: Option<RuntimeContext>,
    plan: Value,
    subscripts: Value,
    rhs: Value,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref().ok_or_else(required)?;
    crate::context::validate_plan_index_receiver(runtime, &plan)?;
    let path = parse_standard_substruct_with_context(Some(runtime), &subscripts)?;
    let first = path.steps().first().ok_or_else(invalid_key)?;
    match first.kind() {
        ObjectIndexKind::Paren => {
            plan_key(first)?;
            Err(error(
                "RunMat:buildplan:TaskAssignmentUnavailable",
                "adding, replacing, or editing a Plan task by name is not supported",
            ))
        }
        ObjectIndexKind::Member => {
            protocol::assign_builtin_subscript_path(
                Some(runtime),
                plan,
                path,
                vec![rhs],
                ObjectAccessContext::default(),
            )
            .await
        }
        ObjectIndexKind::Brace => Err(invalid_key()),
    }
}

fn plan_key(step: &ObjectSubscript) -> BuiltinResult<&str> {
    let ObjectIndexSelector::IndexValues { components } = step.selector() else {
        return Err(invalid_key());
    };
    let [ObjectIndexComponent::Value(key)] = components.as_slice() else {
        return Err(invalid_key());
    };
    let name = match key {
        Value::String(text) => text.as_str(),
        Value::StringArray(text) if text.data().len() == 1 && text.validate_layout().is_ok() => {
            text.data().first().and_then(|value| value.as_str())
        }
        _ => None,
    };
    name.filter(|name| !name.is_empty()).ok_or_else(invalid_key)
}

fn invalid_key() -> crate::RuntimeError {
    error(
        "RunMat:buildplan:InvalidTaskSubscript",
        "index a Plan with one nonempty task-name string scalar in parentheses",
    )
}

fn error(identifier: &'static str, message: &'static str) -> crate::RuntimeError {
    build_runtime_error(message)
        .with_identifier(identifier)
        .with_builtin("buildplan")
        .build()
}
