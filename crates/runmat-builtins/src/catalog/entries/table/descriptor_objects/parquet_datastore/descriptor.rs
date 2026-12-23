use crate::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParquetDatastoreControl {
    ReadSize,
    BlockSize,
    PartitionMethod,
    VariableNames,
    SelectedVariableNames,
    VariableNamingRule,
    OutputType,
    RowTimes,
    RowFilter,
    FileExtensions,
    IncludeSubfolders,
}

impl ParquetDatastoreControl {
    pub const ALL: [Self; 11] = [
        Self::ReadSize,
        Self::BlockSize,
        Self::PartitionMethod,
        Self::VariableNames,
        Self::SelectedVariableNames,
        Self::VariableNamingRule,
        Self::OutputType,
        Self::RowTimes,
        Self::RowFilter,
        Self::FileExtensions,
        Self::IncludeSubfolders,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::ReadSize => "ReadSize",
            Self::BlockSize => "BlockSize",
            Self::PartitionMethod => "PartitionMethod",
            Self::VariableNames => "VariableNames",
            Self::SelectedVariableNames => "SelectedVariableNames",
            Self::VariableNamingRule => "VariableNamingRule",
            Self::OutputType => "OutputType",
            Self::RowTimes => "RowTimes",
            Self::RowFilter => "RowFilter",
            Self::FileExtensions => "FileExtensions",
            Self::IncludeSubfolders => "IncludeSubfolders",
        }
    }

    pub fn parse(label: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|field| field.label().eq_ignore_ascii_case(label))
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ParquetPartitionMethod {
    #[default]
    Auto,
    File,
    Bytes,
    RowGroup,
}

impl ParquetPartitionMethod {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::File => "file",
            Self::Bytes => "bytes",
            Self::RowGroup => "rowgroup",
        }
    }

    pub fn parse_label(label: &str) -> Option<Self> {
        [Self::Auto, Self::File, Self::Bytes, Self::RowGroup]
            .into_iter()
            .find(|method| method.label().eq_ignore_ascii_case(label))
    }
}

const PARQUET_DATASTORE_INTEGER_CONTROL_INPUT: [BuiltinIntegerInputCapability; 1] =
    [BuiltinIntegerInputCapability {
        name: "ReadSize, BlockSize, location, or other constructor argument",
        classes: &[],
        availability: BuiltinIntegerInputAvailability::Rejected,
        scalar_double: BuiltinIntegerScalarDoubleRule::NotApplicable,
        notes: "The documented ReadSize and BlockSize numeric datatype is double, while locations and other constructor options are text, logical, or objects. Typed-integer host or resident arguments reject before gather and cannot be silently ignored.",
    }];
pub const PARQUET_DATASTORE_INTEGER_CAPABILITIES: [BuiltinIntegerCapabilityDescriptor; 1] =
    [BuiltinIntegerCapabilityDescriptor {
        form: "pds = parquetDatastore(location, typed_integer_argument...)",
        inputs: &PARQUET_DATASTORE_INTEGER_CONTROL_INPUT,
        computation_domain: BuiltinIntegerComputationDomain::Structural,
        output_class: BuiltinIntegerOutputClassRule::FunctionSpecific,
        overflow: BuiltinIntegerOverflowRule::Error,
        backend: BuiltinIntegerBackendRule::HostOnly,
        overload: BuiltinIntegerOverloadKind::StructuralParameter,
        notes: "The constructor records supported host metadata only. Integer Parquet columns belong to parquetread/read datastore operations, not to this constructor input surface.",
    }];

pub const PARQUET_DATASTORE_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.PARQUET_DATASTORE.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:parquetDatastore:TooManyOutputs"),
    when: "The caller requests more outputs than the operation returns.",
    message: "too many output arguments",
};
pub const PARQUET_DATASTORE_LOCATION_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.PARQUET_DATASTORE.LOCATION",
    identifier: Some("RunMat:parquetDatastore:Location"),
    when: "The location is not a supported nonempty text specification or a FileSet.",
    message:
        "use nonempty text paths, a cell array of character vectors, or a fresh selected FileSet",
};
const LOCATION: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "location",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "File or folder specification, or a fresh selected FileSet.",
};
const DATASTORE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "ds",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Scalar Parquet datastore handle; aliases share one session-local cursor.",
};
pub const PARQUET_DATASTORE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "ds = parquetDatastore(location)",
            inputs: &[LOCATION],
            outputs: &[DATASTORE],
        },
        BuiltinSignatureDescriptor {
            label: "ds = parquetDatastore(location, Name, Value...)",
            inputs: &[
                LOCATION,
                BuiltinParamDescriptor { name: "Name,Value", ty: BuiltinParamType::NameValuePairs, arity: BuiltinParamArity::Variadic, default: None, description: "ReadSize, PartitionMethod, BlockSize, VariableNames, SelectedVariableNames, VariableNamingRule, OutputType, RowTimes, RowFilter, FileExtensions, and IncludeSubfolders." },
            ],
            outputs: &[DATASTORE],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        super::super::super::shared::TABLE_ERROR_INVALID_ARGUMENT,
        PARQUET_DATASTORE_TOO_MANY_OUTPUTS,
        PARQUET_DATASTORE_LOCATION_ERROR,
    ],
};
