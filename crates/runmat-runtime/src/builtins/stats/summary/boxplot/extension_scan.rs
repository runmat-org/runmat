//! One typed Cell traversal for integer and logical extension roles.

use super::*;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct NumericRoles {
    pub(super) integer: bool,
    pub(super) logical: bool,
}

struct NumericRoleScanner<'a> {
    pending: Vec<std::slice::Iter<'a, Value>>,
    roles: NumericRoles,
}

impl<'a> NumericRoleScanner<'a> {
    fn new(value: &'a Value) -> Self {
        Self {
            pending: vec![std::slice::from_ref(value).iter()],
            roles: NumericRoles::default(),
        }
    }

    fn step(&mut self) -> BuiltinResult<bool> {
        if self.roles.integer && self.roles.logical {
            return Ok(false);
        }
        while let Some(frame) = self.pending.last_mut() {
            let Some(value) = frame.next() else {
                self.pending.pop();
                continue;
            };
            self.roles.integer |= value_is_integer_numeric(value);
            self.roles.logical |= value_is_logical_numeric(value);
            if let Value::Cell(cell) = value {
                self.pending.try_reserve(1).map_err(|error| {
                    allocation_failure(
                        "boxplot: extension metadata exceeds available memory",
                        error,
                    )
                })?;
                self.pending.push(cell.data().iter());
            }
            return Ok(true);
        }
        Ok(false)
    }
}

pub(super) fn numeric_roles(value: &Value) -> BuiltinResult<NumericRoles> {
    let mut scanner = NumericRoleScanner::new(value);
    while scanner.step()? {}
    Ok(scanner.roles)
}

pub(super) async fn numeric_roles_cooperative(
    value: &Value,
    cooperation: &mut super::cooperation::BoxplotCooperation,
) -> BuiltinResult<NumericRoles> {
    cooperation.completed(0).await?;
    let mut scanner = NumericRoleScanner::new(value);
    while scanner.step()? {
        cooperation.completed(1).await?;
    }
    Ok(scanner.roles)
}

#[cfg(test)]
mod tests;
