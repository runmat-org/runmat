use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum BuiltinOutputMode {
    Fixed,
    ByRequestedOutputCount,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum BuiltinCompletionPolicy {
    Public,
    MethodOnly,
    HiddenInternal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum BuiltinParamArity {
    Required,
    Optional,
    Variadic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum BuiltinParamType {
    Any,
    NumericScalar,
    IntegerScalar,
    StringScalar,
    NumericArray,
    LogicalArray,
    SizeArg,
    LikePrototype,
    AxesHandle,
    StyleSpec,
    PropertyName,
    PropertyValue,
    Callable,
}

#[derive(Debug, Clone, Serialize)]
pub struct BuiltinParamDescriptor {
    pub name: &'static str,
    pub ty: BuiltinParamType,
    pub arity: BuiltinParamArity,
    pub default: Option<&'static str>,
    pub description: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct BuiltinSignatureDescriptor {
    pub label: &'static str,
    pub inputs: &'static [BuiltinParamDescriptor],
    pub outputs: &'static [BuiltinParamDescriptor],
}

#[derive(Debug, Clone, Serialize)]
pub struct BuiltinErrorDescriptor {
    pub code: &'static str,
    pub identifier: Option<&'static str>,
    pub when: &'static str,
    pub message: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct BuiltinDescriptor {
    pub signatures: &'static [BuiltinSignatureDescriptor],
    pub output_mode: BuiltinOutputMode,
    pub completion_policy: BuiltinCompletionPolicy,
    pub errors: &'static [BuiltinErrorDescriptor],
}

#[derive(Debug, Clone, Copy)]
pub enum OptionSlot<K> {
    Positional,
    Option(K),
    Deferred,
}

#[derive(Debug, Clone, Copy)]
pub enum OptionLayoutError {
    UnknownName(usize),
    MissingValue(usize),
}

/// Return each value's index in the controls after the subject. A known
/// option in the first slot always starts a pair. For unknown first arguments
/// only one of the two layouts can consume every pair.
pub fn bind_optional_then_pairs<K, E>(
    count: usize,
    mut key: impl FnMut(usize) -> Result<Option<OptionSlot<K>>, E>,
    mut bind: impl FnMut(usize, OptionSlot<K>) -> Result<(), E>,
    error: impl Fn(OptionLayoutError) -> E,
) -> Result<(), E> {
    let mut i = 0;
    while i < count {
        let control = match key(i)? {
            None if i == 0 => OptionSlot::Positional,
            Some(OptionSlot::Deferred) if i == 0 && count % 2 == 1 => OptionSlot::Positional,
            Some(c @ (OptionSlot::Option(_) | OptionSlot::Deferred)) => c,
            _ => return Err(error(OptionLayoutError::UnknownName(i))),
        };
        if !matches!(&control, OptionSlot::Positional) {
            if i + 1 == count {
                return Err(error(OptionLayoutError::MissingValue(i)));
            }
            i += 1;
        }
        bind(i, control)?;
        i += 1;
    }
    Ok(())
}
