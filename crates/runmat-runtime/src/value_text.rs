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
mod tests;
