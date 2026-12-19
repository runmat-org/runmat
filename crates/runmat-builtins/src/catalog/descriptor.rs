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

/// Positional declaration used by nargin and nargout. The input binding can
/// accept additional control arguments without declaring a varargin slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct DeclaredArity {
    pub variadic: bool,
    pub fixed: usize,
}

impl DeclaredArity {
    fn from_params(params: &[BuiltinParamDescriptor]) -> Self {
        let fixed = params
            .iter()
            .filter(|p| p.arity != BuiltinParamArity::Variadic)
            .count();
        Self {
            variadic: fixed != params.len(),
            fixed,
        }
    }
}

impl BuiltinDescriptor {
    pub fn declared_inputs(&self) -> Option<DeclaredArity> {
        self.signatures
            .iter()
            .map(|signature| {
                let params = signature.inputs;
                match params {
                    // A prototype controls output representation. Count the
                    // original declaration when the base form exists.
                    [base @ .., key, prototype]
                        if key.ty == BuiltinParamType::StringScalar
                            && prototype.ty == BuiltinParamType::LikePrototype
                            && self.signatures.iter().any(|s| {
                                s.inputs.len() == base.len()
                                    && s.inputs.iter().zip(base).all(|(a, b)| {
                                        a.name == b.name && a.arity == b.arity && a.ty == b.ty
                                    })
                            }) =>
                    {
                        DeclaredArity::from_params(base)
                    }
                    // Two repeated slots describe a name/value pair. Its width
                    // contributes to the declaration just once.
                    [base @ .., name, value]
                        if name.arity == BuiltinParamArity::Variadic
                            && value.arity == BuiltinParamArity::Variadic
                            && name.ty == BuiltinParamType::StringScalar
                            && value.ty == BuiltinParamType::Any =>
                    {
                        let mut arity = DeclaredArity::from_params(base);
                        arity.fixed += 2;
                        arity
                    }
                    _ => DeclaredArity::from_params(params),
                }
            })
            .max()
    }

    pub fn declared_outputs(&self) -> Option<DeclaredArity> {
        self.signatures
            .iter()
            .map(|s| DeclaredArity::from_params(s.outputs))
            .max()
    }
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

/// Call forms with a required prefix, an optional positional argument and
/// repeated name/value pairs. Specialized dimensions are bound separately.
#[derive(Clone, Copy, Debug)]
pub struct OptionForms {
    pub required: usize,
    positional: bool,
    pairs: bool,
    pairs_after_positional: bool,
}

impl OptionForms {
    pub const fn compile(signatures: &[BuiltinSignatureDescriptor]) -> Self {
        let required = signatures[0].inputs.len();
        let mut forms = Self {
            required,
            positional: false,
            pairs: false,
            pairs_after_positional: false,
        };
        let mut i = 0;
        while i < signatures.len() {
            let args = signatures[i].inputs;
            let extra = args.len() - required;
            if extra > 0 && matches!(args[args.len() - 1].arity, BuiltinParamArity::Variadic) {
                match extra {
                    2 => forms.pairs = true,
                    3 => forms.pairs_after_positional = true,
                    _ => {
                        panic!("expected a name/value tail after the prefix or positional argument")
                    }
                }
            } else if extra == 1 {
                forms.positional = true;
            }
            i += 1;
        }
        forms
    }

    /// Return each value's index in the controls after the subject. A known
    /// option in the first slot always starts a pair. For unknown first arguments
    /// only one of the two layouts can consume every pair.
    pub fn bind<K, E>(
        self,
        count: usize,
        mut key: impl FnMut(usize) -> Result<Option<OptionSlot<K>>, E>,
        mut bind: impl FnMut(usize, OptionSlot<K>) -> Result<(), E>,
        error: impl Fn(OptionLayoutError) -> E,
    ) -> Result<(), E> {
        let mut pairs_allowed = self.pairs;
        let mut i = 0;
        while i < count {
            let control = match key(i)? {
                None if i == 0 && self.positional => OptionSlot::Positional,
                Some(OptionSlot::Deferred) if i == 0 && self.positional && count % 2 == 1 => {
                    OptionSlot::Positional
                }
                Some(c @ (OptionSlot::Option(_) | OptionSlot::Deferred)) if pairs_allowed => c,
                _ => return Err(error(OptionLayoutError::UnknownName(i))),
            };
            if matches!(&control, OptionSlot::Positional) {
                pairs_allowed = self.pairs_after_positional;
            } else {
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
}

/// A set of names whose documented controls accept case-insensitive prefixes.
/// Resolve an exact name even when a longer name starts with the same text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptionNameError {
    Unknown,
    Ambiguous,
}

pub fn resolve_option_name<K: Copy>(
    name: &str,
    choices: &[(&str, K)],
) -> Result<K, OptionNameError> {
    if name.is_empty() {
        return Err(OptionNameError::Unknown);
    }
    let mut candidate = Err(OptionNameError::Unknown);
    for &(label, key) in choices {
        if label.eq_ignore_ascii_case(name) {
            return Ok(key);
        }
        if label
            .get(..name.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(name))
        {
            candidate = match candidate {
                Err(OptionNameError::Unknown) => Ok(key),
                _ => Err(OptionNameError::Ambiguous),
            };
        }
    }
    candidate
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MappingOption {
    UniformOutput,
    ErrorHandler,
}

impl MappingOption {
    pub fn parse(name: &str) -> Result<Self, OptionNameError> {
        resolve_option_name(
            name.trim(),
            &[
                ("UniformOutput", Self::UniformOutput),
                ("ErrorHandler", Self::ErrorHandler),
            ],
        )
    }
}
