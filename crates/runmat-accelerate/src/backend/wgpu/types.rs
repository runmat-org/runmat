pub use crate::wgsl::NumericPrecision;

impl NumericPrecision {
    pub fn as_str(&self) -> &'static str {
        match self {
            NumericPrecision::F32 => "f32",
            NumericPrecision::F64 => "f64",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BinaryOpCode {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    Hypot = 4,
    Atan2 = 5,
    Pow = 6,
    Max = 7,
    Min = 8,
}

#[derive(Clone, Copy)]
pub enum UnaryOpCode {
    Sin = 0,
    Cos = 1,
    Abs = 2,
    Exp = 3,
    Log = 4,
    Sqrt = 5,
    Sign = 6,
    Real = 7,
    Imag = 8,
    Conj = 9,
    Angle = 10,
    Expm1 = 11,
    Log1p = 12,
    Log10 = 13,
    Log2 = 14,
    Pow2 = 15,
    Floor = 16,
    Ceil = 17,
    Fix = 18,
    Tan = 19,
    Asin = 20,
    Acos = 21,
    Atan = 22,
    Sinh = 23,
    Cosh = 24,
    Tanh = 25,
    Asinh = 26,
    Acosh = 27,
    Atanh = 28,
    Gamma = 29,
    Factorial = 30,
    Single = 31,
    NextPow2 = 32,
    Sinc = 33,
    Heaviside = 34,
    Erf = 35,
    Gammaln = 36,
    Round = 37,
    Erfcinv = 38,
    Spacing = 39,
    StudentTMean = 40,
    StudentTVariance = 41,
}

#[derive(Clone, Copy)]
pub enum ScalarOpCode {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    RSub = 4,
    RDiv = 5,
    Max = 6,
    Min = 7,
    MaxOmit = 8,
    MinOmit = 9,
}

#[derive(Clone, Copy)]
pub enum GlobalReduceOp {
    Sum = 0,
    Prod = 1,
    Min = 2,
    Max = 3,
    CountNonZero = 4,
}

#[derive(Clone, Copy)]
pub enum DimReduceOp {
    Sum = 0,
    Mean = 1,
    Prod = 2,
    AnyInclude = 3,
    AnyOmit = 4,
    AllInclude = 5,
    AllOmit = 6,
    CountNonZero = 7,
}

#[derive(Clone, Copy)]
pub enum DimReduceExtrema {
    // Uniform bit zero selects maximum, bit one omits NaNs.
    Min = 0,
    Max = 1,
    MinOmitNan = 2,
    MaxOmitNan = 3,
}
