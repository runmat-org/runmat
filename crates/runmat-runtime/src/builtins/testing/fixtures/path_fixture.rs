use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::{BuiltinResult, RuntimeError};
use runmat_value::{ObjectInstance, Value};

use super::fixture::{FIXTURE_CLASS, PATH_FIXTURE_CLASS};
use crate::builtins::common::path_state::TestPathFixtureScope;
use crate::builtins::common::validation::value_text_scalar_string;
use crate::builtins::io::repl_fs::{addpath, genpath};

/// The selected PathFixture constructor's setup contract, independent of the
/// handle's display label or identity. Inheriting the same floor state
/// requires the same ordered canonical folders, recursive rule and placement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PathConfiguration {
    pub(super) folders: Vec<String>,
    pub(super) include_subfolders: bool,
    pub(super) at_end: bool,
}

/// Keep the exact configured fixture handle rooted while one test session
/// selects it by its setup contract.
#[doc(hidden)]
pub struct RetainedPathFixture {
    issuer: crate::context::RuntimeContextLocalId,
    receiver: RootedValue,
    configuration: PathConfiguration,
}

pub(crate) fn empty_test_fixture_array(
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    use crate::execution::object_array::{Class, ObjectArrayConstruction};
    ObjectArrayConstruction::new(
        runtime,
        Class::Name(FIXTURE_CLASS.display_name()),
        0,
        &[1, 0],
        std::iter::empty(),
        true,
    )?
    .finish()
}

pub(crate) fn prebuilt_fixture_members(value: &Value) -> BuiltinResult<&[Value]> {
    let members = match value {
        Value::HandleObject(_) => std::slice::from_ref(value),
        Value::ObjectArray(array)
            if fixture_vector(array.shape())
                && crate::class_registry::is_class_or_subclass(
                    array.class_name(),
                    &FIXTURE_CLASS.owned(),
                ) =>
        {
            array.data()
        }
        Value::Tensor(array)
            if array.shape() == [0, 0]
                && array.numeric_dtype() == runmat_value::NumericDType::F64 =>
        {
            &[]
        }
        _ => return Err(path_error("PrebuiltFixtures must be a Fixture vector")),
    };
    if members.iter().any(|fixture| {
        !matches!(fixture, Value::HandleObject(handle)
            if crate::is_handle_valid(handle)
                && crate::class_registry::is_class_or_subclass(&handle.class_name, &FIXTURE_CLASS.owned()))
    }) {
        return Err(path_error("PrebuiltFixtures must contain live Fixture handles"));
    }
    Ok(members)
}

fn fixture_vector(shape: &[usize]) -> bool {
    let rows = shape.first().copied().unwrap_or(1);
    let columns = shape.get(1).copied().unwrap_or(1);
    shape.iter().skip(2).all(|&extent| extent == 1)
        && (rows == 1 || columns == 1 || (rows == 0 && columns == 0))
}

impl RetainedPathFixture {
    pub fn capture_prebuilt(runtime: &RuntimeContext, values: &Value) -> BuiltinResult<Vec<Self>> {
        let _scope = runtime.enter();
        crate::testing::ensure_testing_classes();
        prebuilt_fixture_members(values)?
            .iter()
            .filter(|fixture| {
                matches!(fixture, Value::HandleObject(handle) if handle.class_name.is(PATH_FIXTURE_CLASS))
            })
            .map(|fixture| Self::capture(runtime, fixture))
            .collect()
    }

    pub fn capture(runtime: &RuntimeContext, fixture: &Value) -> BuiltinResult<Self> {
        let _scope = runtime.enter();
        let Value::HandleObject(handle) = fixture else {
            return Err(path_error("a retained PathFixture must be a handle"));
        };
        if !handle.class_name.is(PATH_FIXTURE_CLASS) || !crate::is_handle_valid(handle) {
            return Err(path_error("a live builtin PathFixture is required"));
        }
        let configuration = runmat_gc::gc_with_value(&handle.target, |value| match value {
            Value::Object(object)
                if object.is_class(PATH_FIXTURE_CLASS)
                    && object.selected_class().is_none()
                    && !object.has_native_payload() =>
            {
                PathConfiguration::from_object(object)
            }
            _ => Err(path_error("PathFixture has an unrelated handle target")),
        })
        .map_err(|error| path_error(&format!("could not read PathFixture: {error}")))??;
        let receiver = RootedValue::in_context(fixture.clone(), runtime)?;
        Ok(Self {
            issuer: runtime.local_identity(),
            receiver,
            configuration,
        })
    }

    pub fn receiver(&self) -> &Value {
        self.receiver.value()
    }

    pub fn compatible_with(&self, other: &Self) -> bool {
        self.configuration == other.configuration
    }

    pub async fn activate<'fixture>(
        &'fixture self,
        runtime: &RuntimeContext,
        prebuilt: &'fixture [Self],
    ) -> BuiltinResult<ActivePathFixture<'fixture>> {
        self.require_current(runtime)?;
        let mut compatible = prebuilt
            .iter()
            .filter(|candidate| self.compatible_with(candidate));
        let (fixture, scope) = match compatible.next() {
            Some(_) if compatible.next().is_some() => {
                return Err(path_error(
                    "more than one prebuilt fixture matches the selected PathFixture",
                ))
            }
            Some(retained) => {
                retained.require_current(runtime)?;
                (retained, None)
            }
            None => (self, Some(self.configuration.setup(runtime).await?)),
        };
        Ok(ActivePathFixture { fixture, scope })
    }

    fn require_current(&self, runtime: &RuntimeContext) -> BuiltinResult<()> {
        if self.issuer != runtime.local_identity()
            || !matches!(self.receiver.value(), Value::HandleObject(handle) if crate::is_handle_valid(handle))
        {
            return Err(path_error(
                "the retained PathFixture receiver or selected session has retired",
            ));
        }
        Ok(())
    }
}

#[doc(hidden)]
pub struct ActivePathFixture<'fixture> {
    fixture: &'fixture RetainedPathFixture,
    scope: Option<TestPathFixtureScope>,
}

impl ActivePathFixture<'_> {
    pub fn retained_receiver(&self) -> RootedValue {
        self.fixture.receiver.clone()
    }

    pub fn receiver(&self) -> &Value {
        self.fixture.receiver()
    }

    /// A prebuilt instance has no setup to tear down. Dropping a
    /// runner-owned fixture also retires the same exact path scope.
    pub fn finish(self) -> BuiltinResult<()> {
        self.scope
            .map_or(Ok(()), TestPathFixtureScope::restore)
            .map_err(|source| path_error(&source.to_string()))
    }
}

impl PathConfiguration {
    pub(super) async fn parse(
        runtime: Option<&RuntimeContext>,
        args: &crate::call::BuiltinArguments,
    ) -> BuiltinResult<(Self, String)> {
        if !runmat_builtins::PATH_FIXTURE_DESCRIPTOR.accepts_input_count(args.len()) {
            return Err(path_error(
                "expected folders and optional IncludingSubfolders and Position",
            ));
        }
        let folders = folder_names(&args[0])?;
        let mut include_subfolders = None;
        let mut at_end = None;
        for index in (1..args.len()).step_by(2) {
            match value_text_scalar_string(&args[index]).as_deref() {
                Some(name)
                    if name.eq_ignore_ascii_case("IncludingSubfolders")
                        && include_subfolders.is_none() =>
                {
                    include_subfolders =
                        Some(logical_scalar(&args[index + 1]).ok_or_else(|| {
                            path_error("IncludingSubfolders must be logical or numeric 0 or 1")
                        })?);
                }
                Some(name) if name.eq_ignore_ascii_case("Position") && at_end.is_none() => {
                    let position = value_text_scalar_string(&args[index + 1])
                        .ok_or_else(|| path_error("Position must be begin or end"))?;
                    at_end = Some(parse_position(&position)?);
                }
                _ => return Err(path_error("unknown or repeated fixture option")),
            }
        }
        let legacy_first = folders[0].clone();
        let normalize = async {
            let mut canonical = Vec::with_capacity(folders.len());
            for folder in folders {
                canonical.extend(genpath::test_fixture_folders(&folder, false).await?);
            }
            Ok::<_, RuntimeError>(canonical)
        };
        let folders = match runtime {
            Some(runtime) => runtime.scope(normalize).await?,
            None => normalize.await?,
        };
        Ok((
            Self {
                folders,
                include_subfolders: include_subfolders.unwrap_or(false),
                at_end: at_end.unwrap_or(false),
            },
            legacy_first,
        ))
    }

    pub(super) fn from_object(object: &ObjectInstance) -> BuiltinResult<Self> {
        let folders = object
            .property("Folders")
            .ok_or_else(|| path_error("fixture has no selected folders"))?;
        let include_subfolders = match object.property("IncludeSubfolders") {
            Some(Value::Bool(value)) => *value,
            _ => return Err(path_error("fixture has no selected inclusion rule")),
        };
        let position = object
            .property("Position")
            .and_then(value_text_scalar_string)
            .ok_or_else(|| path_error("fixture has no selected position"))?;
        Ok(Self {
            folders: folder_names(folders)?,
            include_subfolders,
            at_end: parse_position(&position)?,
        })
    }

    pub(super) async fn setup(
        &self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<TestPathFixtureScope> {
        let directories = if self.include_subfolders {
            runtime
                .scope(async {
                    let mut directories = Vec::new();
                    for folder in &self.folders {
                        directories.extend(genpath::test_fixture_folders(folder, true).await?);
                    }
                    Ok::<_, RuntimeError>(directories)
                })
                .await?
        } else {
            self.folders.clone()
        };
        addpath::install_test_fixture_path(runtime, directories, self.at_end).await
    }
}

fn parse_position(value: &str) -> BuiltinResult<bool> {
    if value.eq_ignore_ascii_case("begin") {
        Ok(false)
    } else if value.eq_ignore_ascii_case("end") {
        Ok(true)
    } else {
        Err(path_error("Position must be begin or end"))
    }
}

fn folder_names(value: &Value) -> BuiltinResult<Vec<String>> {
    let bad = || path_error("folders must be nonempty text or an array of folder names");
    text_list(value, bad)
}

pub(super) fn text_list(
    value: &Value,
    bad: impl Fn() -> RuntimeError + Copy,
) -> BuiltinResult<Vec<String>> {
    let paths = match value {
        Value::StringArray(strings) => strings
            .data()
            .iter()
            .map(|name| name.as_str().map(str::to_owned).ok_or_else(bad))
            .collect::<BuiltinResult<_>>()?,
        Value::Cell(paths) => paths
            .data()
            .iter()
            .map(|name| {
                if !matches!(name, Value::CharArray(_)) {
                    return Err(bad());
                }
                value_text_scalar_string(name).ok_or_else(bad)
            })
            .collect::<BuiltinResult<_>>()?,
        _ => vec![value_text_scalar_string(value).ok_or_else(bad)?],
    };
    if paths.is_empty()
        || paths
            .iter()
            .any(|path| path.is_empty() || path.contains('\0'))
    {
        return Err(bad());
    }
    Ok(paths)
}

fn logical_scalar(value: &Value) -> Option<bool> {
    let number = match value {
        Value::Bool(value) => return Some(*value),
        Value::LogicalArray(value) if value.data.len() == 1 => return Some(value.data[0] != 0),
        Value::Num(value) => *value,
        Value::Int(value) => value.try_to_u64()? as f64,
        Value::Tensor(value) if value.len() == 1 => value.numeric_value_at(0)?.materialize_f64(),
        _ => return None,
    };
    match number {
        0.0 => Some(false),
        1.0 => Some(true),
        _ => None,
    }
}

fn path_error(message: &str) -> RuntimeError {
    crate::build_runtime_error(format!("PathFixture: {message}"))
        .with_builtin("PathFixture")
        .with_identifier("RunMat:Testing:InvalidFixture")
        .build()
}
