//! Shared MAT-file format helpers.

use runmat_value::NumericStorage;

/// MAT-file data types used in Level 5 files.
pub const MI_INT8: u32 = 1;
pub const MI_UINT8: u32 = 2;
pub const MI_INT16: u32 = 3;
pub const MI_UINT16: u32 = 4;
pub const MI_INT32: u32 = 5;
pub const MI_UINT32: u32 = 6;
pub const MI_SINGLE: u32 = 7;
pub const MI_DOUBLE: u32 = 9;
pub const MI_INT64: u32 = 12;
pub const MI_UINT64: u32 = 13;
pub const MI_MATRIX: u32 = 14;
pub const MI_COMPRESSED: u32 = 15;
pub const MI_UTF8: u32 = 16;
pub const MI_UTF16: u32 = 17;
/// Level-5 stores both string arrays and character cells as mxCELL.
/// Only this producer explicitly assigns miUTF16 rows to string data.
pub const TEXT_HEADER: &[u8] = b"MATLAB 5.0 MAT-file, RunMat save; string rows=miUTF16";
pub const MI_UTF32: u32 = 18;

/// Number of bytes in the MAT-file header.
pub const MAT_HEADER_LEN: usize = 128;

/// Logical flag bit in the array flags word.
pub const FLAG_LOGICAL: u32 = 1 << 9;
/// Level 5 reserves bit 10 for global variables and bit 11 for complex data.
pub const FLAG_COMPLEX: u32 = 1 << 11;

/// Representation of a MAT-file array.
#[derive(Clone, Debug)]
pub struct MatArray {
    pub class: MatClass,
    pub dims: Vec<usize>,
    pub data: MatData,
}

/// MAT-file array class (mirrors MATLAB mxClassID values we emit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatClass {
    Double,
    Single,
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Int64,
    UInt64,
    Logical,
    Char,
    Cell,
    Struct,
    /// One Level-5 matrix per handle, stored as a scalar struct inside
    /// the same sequence carrier as cells. Never evaluate expressions on load.
    Function,
    Object,
    Sparse,
}

impl MatClass {
    /// Convert the class to the numeric code used in MAT-file array flags.
    pub fn class_code(&self) -> u32 {
        match self {
            MatClass::Double => 6,
            MatClass::Single => 7,
            MatClass::Int8 => 8,
            MatClass::UInt8 => 9,
            MatClass::Int16 => 10,
            MatClass::UInt16 => 11,
            MatClass::Int32 => 12,
            MatClass::UInt32 => 13,
            MatClass::Int64 => 14,
            MatClass::UInt64 => 15,
            MatClass::Logical => 9,
            MatClass::Char => 4,
            MatClass::Cell => 1,
            MatClass::Struct => 2,
            MatClass::Function => 16,
            MatClass::Object => 3,
            MatClass::Sparse => 5,
        }
    }

    /// Convert from a numeric class code.
    pub fn from_class_code(code: u32) -> Option<Self> {
        match code {
            6 => Some(MatClass::Double),
            7 => Some(MatClass::Single),
            8 => Some(MatClass::Int8),
            9 => Some(MatClass::UInt8),
            10 => Some(MatClass::Int16),
            11 => Some(MatClass::UInt16),
            12 => Some(MatClass::Int32),
            13 => Some(MatClass::UInt32),
            14 => Some(MatClass::Int64),
            15 => Some(MatClass::UInt64),
            4 => Some(MatClass::Char),
            1 => Some(MatClass::Cell),
            2 => Some(MatClass::Struct),
            16 => Some(MatClass::Function),
            3 => Some(MatClass::Object),
            5 => Some(MatClass::Sparse),
            _ => None,
        }
    }
}

/// MAT-file data payload variants we currently support.
#[derive(Clone, Debug)]
pub enum MatData {
    Numeric {
        real: NumericStorage,
        imag: Option<NumericStorage>,
    },
    Logical {
        data: Vec<u8>,
    },
    Strings {
        values: Vec<runmat_value::StringElement>,
    },
    McosProperties {
        name: &'static str,
        fields: Vec<MatArray>,
    },
    /// Data only. The reader checks the selected class and every stored
    /// property before permitting restoration. Scalar references can alias.
    McosProject {
        name: String,
        class: u32,
        objects: Vec<u32>,
        payload: Option<std::sync::Arc<MatArray>>,
    },
    McosReference {
        name: &'static str,
        object: u32,
        class: u32,
    },
    StringRow {
        data: Vec<u16>,
    },
    Char {
        data: Vec<u16>,
    },
    Cell {
        elements: Vec<MatArray>,
    },
    /// Fields are field-major: field f of element e is at `f * count + e`.
    /// The Level-5 byte codec reorders to the file's element-major order.
    Struct {
        field_names: Vec<String>,
        field_values: Vec<MatArray>,
    },
    /// Level-5 mxOBJECT_CLASS: class name followed by struct-style fields.
    /// This is a codec node, not a resolved Runtime object or class authority.
    Object {
        class_name: String,
        field_names: Vec<String>,
        field_values: Vec<MatArray>,
    },
    Sparse {
        rows: usize,
        cols: usize,
        col_ptrs: Vec<usize>,
        row_indices: Vec<usize>,
        values: NumericStorage,
        logical: bool,
    },
}
