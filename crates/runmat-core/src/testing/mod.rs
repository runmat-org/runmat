mod attempt;
mod case_observations;
mod discovery;
mod executor;
mod procedure;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use procedure::function_name as test_procedure_function_name;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use procedure::method_name as test_procedure_method_name;
mod run;
mod run_parallel;
mod runner_text;
pub(crate) mod runtime_adapter;
mod shared_fixtures;
mod source_catalog;
mod snapshot_environment;
mod value;
pub(crate) use value::from_json as test_parameter_from_json;

pub use attempt::{CoreTestAttempt, CoreTestClassGroup};
pub use executor::CoreTestExecutor;
pub use run::CoreTestRun;
