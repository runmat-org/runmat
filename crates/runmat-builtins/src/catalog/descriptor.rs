use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum BuiltinOutputMode {
    Fixed,
    ByRequestedOutputCount,
    /// One output per input, with a statement form that discards all outputs.
    MatchInputsOrDiscard,
    /// One output per input, or replicate one input to any output count.
    MatchInputsOrReplicate,
    /// Request any prefix of the coordinate grids, or replicate a single axis.
    UpToInputsOrReplicate,
    /// One optional result per argument after the first control input.
    UpToTrailingInputs,
    /// Return the default result list or one result per explicit selector
    /// after the subject and pattern.
    RegexSelectors,
    /// Statement and value forms differ by an explicit output-name argument.
    NamedOutputs,
    /// Each signature declares the exact number of results. A single
    /// result may also be evaluated as a statement.
    ExactResults,
    /// Several scalar dimension selectors require one result per selector
    /// when the caller asks for more than one result.
    DimensionSelectors,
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
    NumericOrCategoricalArray,
    LogicalArray,
    SizeArg,
    LikePrototype,
    AxesHandle,
    StyleSpec,
    PropertyName,
    PropertyValue,
    /// A variadic tail of complete (name, value) pairs.
    NameValuePairs,
    /// One or more complete (name, value) pairs.
    NonEmptyNameValuePairs,
    /// Complete option pairs with a fixed upper bound on the number of names.
    BoundedNameValuePairs(u8),
    /// Complete key/value pairs with no text restriction on keys.
    KeyValuePairs,
    Callable,
}

#[derive(Debug, Clone, Copy, Serialize)]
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

impl BuiltinParamDescriptor {
    pub(crate) const fn optional(name: &'static str, description: &'static str) -> Self {
        Self {
            name,
            description,
            arity: BuiltinParamArity::Optional,
            ..Self::option_value(name)
        }
    }

    pub(crate) const fn options(limit: u8, description: &'static str) -> Self {
        Self {
            name: "options",
            description,
            arity: BuiltinParamArity::Variadic,
            ty: BuiltinParamType::BoundedNameValuePairs(limit),
            default: None,
        }
    }

    pub(crate) const fn option_name(name: &'static str, description: &'static str) -> Self {
        Self {
            name,
            ty: BuiltinParamType::StringScalar,
            arity: BuiltinParamArity::Required,
            default: None,
            description,
        }
    }

    pub(crate) const fn option_value(name: &'static str) -> Self {
        Self {
            name,
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Value for the preceding option.",
        }
    }

    /// Indices of option names within an already selected argument tail.
    pub fn pair_offsets(&self, count: usize) -> Option<std::iter::StepBy<std::ops::Range<usize>>> {
        ((self.ty == BuiltinParamType::NameValuePairs
            || matches!(self.ty,BuiltinParamType::BoundedNameValuePairs(limit) if count<=usize::from(limit)*2)
            || (self.ty == BuiltinParamType::NonEmptyNameValuePairs && count >= 2))
            && self.arity == BuiltinParamArity::Variadic
            && count.is_multiple_of(2))
        .then(|| (0..count).step_by(2))
    }
}

impl BuiltinSignatureDescriptor {
    /// Check cardinality, including complete pairs. Selected forms still
    /// validate value domains, option names and mandatory positional types.
    pub fn accepts_input_count(&self, count: usize) -> bool {
        let mut required = 0;
        let mut variadic = false;
        for input in self.inputs {
            match input.arity {
                BuiltinParamArity::Required => required += 1,
                BuiltinParamArity::Optional => (),
                BuiltinParamArity::Variadic => variadic = true,
            }
        }
        if count < required {
            return false;
        }
        let tail = self.inputs.last().map(|p| p.ty);
        if let Some(BuiltinParamType::BoundedNameValuePairs(limit)) = tail {
            let optional = (self.inputs.len() - required).saturating_sub(1);
            let extra = count - required;
            return extra <= optional + 2 * usize::from(limit)
                && (optional > 0 || extra.is_multiple_of(2));
        }
        if tail == Some(BuiltinParamType::NonEmptyNameValuePairs) && count - required < 2 {
            return false;
        }
        if matches!(
            tail,
            Some(
                BuiltinParamType::NameValuePairs
                    | BuiltinParamType::NonEmptyNameValuePairs
                    | BuiltinParamType::KeyValuePairs
            )
        ) {
            // Optional positionals can absorb a single odd element. Value
            // dispatch resolves which prefix was actually used.
            return (count - required).is_multiple_of(2) || self.inputs.len() > required + 1;
        }
        variadic || count <= self.inputs.len()
    }
}

impl BuiltinDescriptor {
    /// Select a unique positional overload by its declared inputs and results.
    /// A statement evaluates the one-result form and discards the value.
    /// Callers with optional tails or type-dependent overloads need further binding.
    pub fn positional_form(
        &self,
        inputs: usize,
        outputs: usize,
    ) -> Option<&'static BuiltinSignatureDescriptor> {
        let mut forms = self.signatures.iter().filter(|form| {
            form.inputs.len() == inputs
                && form.outputs.len() == outputs.max(1)
                && form
                    .inputs
                    .iter()
                    .chain(form.outputs)
                    .all(|p| p.arity == BuiltinParamArity::Required)
        });
        let first = forms.next()?;
        forms.next().is_none().then_some(first)
    }

    /// Check counts before value dispatch. A matching form can still require
    /// specific argument types, literal options or dimensions.
    pub fn accepts_counts(&self, inputs: usize, outputs: usize) -> bool {
        if self.output_mode == BuiltinOutputMode::RegexSelectors {
            return self
                .output_limit(Some(inputs))
                .is_some_and(|limit| outputs <= limit);
        }
        match self.output_mode {
            BuiltinOutputMode::DimensionSelectors
                if inputs > 2 && outputs > 1 && outputs != inputs - 1 =>
            {
                return false
            }
            BuiltinOutputMode::UpToTrailingInputs if outputs > inputs.saturating_sub(1) => {
                return false
            }
            BuiltinOutputMode::UpToInputsOrReplicate if inputs != 1 && outputs > inputs => {
                return false
            }
            BuiltinOutputMode::MatchInputsOrDiscard if outputs != 0 && outputs != inputs => {
                return false
            }
            BuiltinOutputMode::MatchInputsOrReplicate if inputs != 1 && outputs != inputs => {
                return false
            }
            _ => {}
        }
        self.signatures.iter().any(|form| {
            form.accepts_input_count(inputs)
                && (self.output_mode != BuiltinOutputMode::ExactResults
                    || outputs == form.outputs.len()
                    || (outputs == 0 && form.outputs.len() == 1))
                && (self.output_mode != BuiltinOutputMode::NamedOutputs
                    || form.outputs.is_empty() == (outputs == 0))
                && (outputs <= form.outputs.len()
                    || form
                        .outputs
                        .iter()
                        .any(|v| v.arity == BuiltinParamArity::Variadic))
        })
    }

    /// Select the option tail after positional dispatch and return the
    /// indices of names. A successful bind also guarantees index+1 exists.
    pub fn option_names(
        &self,
        prefix: usize,
        total: usize,
    ) -> Option<std::iter::StepBy<std::ops::Range<usize>>> {
        let count = total.checked_sub(prefix)?;
        self.signatures.iter().find_map(|form| {
            let (tail, positionals) = form.inputs.split_last()?;
            if tail.pair_offsets(count).is_none()
                || prefix > positionals.len()
                || positionals[prefix..]
                    .iter()
                    .any(|p| p.arity == BuiltinParamArity::Required)
            {
                return None;
            }
            Some((prefix..total).step_by(2))
        })
    }

    pub fn accepts_input_count(&self, count: usize) -> bool {
        self.signatures
            .iter()
            .any(|form| form.accepts_input_count(count))
    }

    /// Indices relative to an option slice after positional arguments have been removed.
    pub fn option_offsets(
        &self,
        prefix: usize,
        tail: usize,
    ) -> Option<impl Iterator<Item = usize>> {
        self.option_names(prefix, prefix.checked_add(tail)?)
            .map(|names| names.map(move |i| i - prefix))
    }

    /// Upper bound across possible forms. An unknown input count keeps
    /// every form eligible. No matching form leaves input diagnostics to
    /// the argument parser. A variadic output leaves the bound open.
    pub fn output_limit(&self, inputs: Option<usize>) -> Option<usize> {
        if self.output_mode == BuiltinOutputMode::UpToTrailingInputs {
            return inputs
                .filter(|&n| self.accepts_input_count(n))
                .map(|n| n.saturating_sub(1));
        }
        if self.output_mode == BuiltinOutputMode::UpToInputsOrReplicate {
            if let Some(n) = inputs.filter(|&n| n > 1 && self.accepts_input_count(n)) {
                return Some(n);
            }
        }
        let mut maximum = None;
        for form in self.signatures {
            if inputs.is_some_and(|n| !form.accepts_input_count(n)) {
                continue;
            }
            if form
                .outputs
                .iter()
                .any(|v| v.arity == BuiltinParamArity::Variadic)
            {
                if self.output_mode == BuiltinOutputMode::RegexSelectors {
                    continue;
                }
                return None;
            }
            maximum = Some(form.outputs.len().max(maximum.unwrap_or(0)));
        }
        if self.output_mode == BuiltinOutputMode::RegexSelectors {
            return Some(maximum?.max(inputs?.saturating_sub(2)));
        }
        maximum
    }

    pub fn declared_inputs(&self) -> Option<DeclaredArity> {
        // Omit an option-only extension only when its declared form
        // exists. A variadic name/value tail alone can be genuine varargin.
        let same_prefix = |params: &[BuiltinParamDescriptor], base: &[BuiltinParamDescriptor]| {
            params.len() == base.len()
                && params
                    .iter()
                    .zip(base)
                    .all(|(a, b)| a.name == b.name && a.arity == b.arity && a.ty == b.ty)
        };
        self.signatures.iter().filter_map(|s|{
            let extension=match s.inputs{
                // A required name/value pair within an existing varargin
                // selects an output form without adding fixed inputs.
                [base @ ..,key,value,tail] if key.ty == BuiltinParamType::StringScalar &&
                    key.arity == BuiltinParamArity::Required && value.arity == BuiltinParamArity::Required &&
                    tail.arity == BuiltinParamArity::Variadic =>
                    self.signatures.iter().any(|other|matches!(other.inputs,
                        [prefix @ ..,rest] if same_prefix(prefix,base) && rest.arity == tail.arity &&
                        rest.ty == tail.ty && rest.name == tail.name)),
                [base @ ..,key,prototype] if key.ty==BuiltinParamType::StringScalar && prototype.ty==BuiltinParamType::LikePrototype =>
                    self.signatures.iter().any(|other|same_prefix(other.inputs,base)),
                [base @ ..,key,value] if key.arity==BuiltinParamArity::Variadic && value.arity==BuiltinParamArity::Variadic && key.ty==BuiltinParamType::StringScalar && value.ty==BuiltinParamType::Any =>
                    self.signatures.iter().any(|other|matches!(other.inputs,
                        [prefix @ ..,fixed_key,option] if same_prefix(prefix,base) &&
                        fixed_key.ty==key.ty && fixed_key.name==key.name &&
                        fixed_key.arity==BuiltinParamArity::Optional && option.arity==BuiltinParamArity::Optional)),
                _=>false,
            };
            (!extension).then(||DeclaredArity::from_params(s.inputs))
        }).max()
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
