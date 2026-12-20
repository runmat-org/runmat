//! User-facing text for values named in error messages.
//!
//! Error messages name a value by its size and class, such as `1x3 double`
//! or `1x1 Point`, and never print its internal representation. Use
//! [`value_text!`](crate::value_text) wherever a message would otherwise
//! format a value with `{:?}`: it gives the size and class for a `Value` (or a
//! reference to one) and the `Debug` text for any other type, such as a shape.

use runmat_value::Value;

#[doc(hidden)]
pub struct Describe<'a, T: ?Sized>(pub &'a T);

#[doc(hidden)]
pub trait DescribeValue {
    fn value_text(&self) -> String;
}

impl DescribeValue for Describe<'_, Value> {
    fn value_text(&self) -> String {
        crate::builtins::introspection::class_identity::describe_value(self.0)
    }
}

impl DescribeValue for Describe<'_, &Value> {
    fn value_text(&self) -> String {
        crate::builtins::introspection::class_identity::describe_value(self.0)
    }
}

impl DescribeValue for Describe<'_, &&Value> {
    fn value_text(&self) -> String {
        crate::builtins::introspection::class_identity::describe_value(self.0)
    }
}

impl DescribeValue for Describe<'_, &mut Value> {
    fn value_text(&self) -> String {
        crate::builtins::introspection::class_identity::describe_value(self.0)
    }
}

#[doc(hidden)]
pub trait DescribeDebug {
    fn value_text(&self) -> String;
}

impl<T: std::fmt::Debug + ?Sized> DescribeDebug for &Describe<'_, T> {
    fn value_text(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// Text for a value in an error message: size and class for a `Value`,
/// `Debug` text for anything else.
#[macro_export]
#[doc(hidden)]
macro_rules! value_text {
    ($value:expr) => {{
        #[allow(unused_imports)]
        use $crate::value_text::{DescribeDebug as _, DescribeValue as _};
        (&$crate::value_text::Describe(&$value)).value_text()
    }};
}

#[cfg(test)]
mod tests {
    use runmat_value::{Tensor, Value};

    #[test]
    fn values_read_as_size_and_class_and_other_types_as_debug() {
        let tensor = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap());
        assert_eq!(crate::value_text!(tensor), "1x3 double");
        let by_ref = &tensor;
        assert_eq!(crate::value_text!(by_ref), "1x3 double");
        assert_eq!(crate::value_text!(Value::Num(2.0)), "1x1 double");
        let cells = Value::Cell(
            runmat_value::CellArray::from_column_major(
                vec![Value::from("first"), Value::from("second")],
                vec![1, 2],
            )
            .unwrap(),
        );
        let message =
            crate::builtins::common::tensor::value_into_tensor_for("sum", cells).unwrap_err();
        assert_eq!(
            message,
            "sum: unsupported input type 1x2 cell; expected numeric or logical values"
        );
        let shape = vec![2usize, 3];
        assert_eq!(crate::value_text!(shape), "[2, 3]");
    }
}
