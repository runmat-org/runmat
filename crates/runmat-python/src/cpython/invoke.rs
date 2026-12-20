use super::interpreter::Interpreter;
use super::support::{attr, c_string, capture_error, checked};
use crate::{PythonCall, PythonError, PythonValue};

impl Interpreter {
    pub(crate) fn invoke(
        &self,
        call: PythonCall,
        managed_roots: &[std::path::PathBuf],
    ) -> Result<Vec<PythonValue>, PythonError> {
        self.with_gil(|this| {
            let result = this.invoke_with_gil(call);
            this.capture_owned_imports_with_gil(managed_roots);
            result
        })
    }

    pub(super) fn invoke_with_gil(
        &self,
        call: PythonCall,
    ) -> Result<Vec<PythonValue>, PythonError> {
        match call {
            PythonCall::GetQualified { name } => {
                let object = self.resolve_qualified(&name)?;
                // Explicit attribute reads can be passed back to Python. Preserve
                // None's identity here while a void method still produces no data.
                if object == self.builtins.none {
                    let retained = self.retain_object(object);
                    if retained.is_err() {
                        self.decref(object);
                    }
                    return retained.map(|value| vec![value]);
                }
                self.convert_owned(object).map(|value| vec![value])
            }
            PythonCall::InvokeQualified { name, arguments } => {
                let callable = self.resolve_qualified(&name)?;
                let result = self.call_object(callable, arguments);
                self.decref(callable);
                result.map(|value| vec![value])
            }
            PythonCall::GetMember { receiver, name } => {
                let receiver = self.object(receiver)?;
                let value = unsafe { attr(&self.api, receiver, &name)? };
                self.convert_owned(value).map(|value| vec![value])
            }
            PythonCall::SetMember {
                receiver,
                name,
                value,
            } => {
                let receiver = self.object(receiver)?;
                let value = self.to_owned(value)?;
                let name = c_string(&name, "attribute name")?;
                // SAFETY: receiver and value are live lane-owned references.
                let status =
                    unsafe { (self.api.py_object_set_attr_string)(receiver, name.as_ptr(), value) };
                self.decref(value);
                self.status(status, "set Python attribute")?;
                Ok(Vec::new())
            }
            PythonCall::InvokeMember {
                receiver,
                name,
                arguments,
            } => {
                let receiver = self.object(receiver)?;
                let callable = unsafe { attr(&self.api, receiver, &name)? };
                let result = self.call_object(callable, arguments);
                self.decref(callable);
                result.map(|value| vec![value])
            }
            PythonCall::GetItem { receiver, index } => {
                let receiver = self.object(receiver)?;
                let index = self.to_owned(index)?;
                // SAFETY: both references are live for the call.
                let value = unsafe { (self.api.py_object_get_item)(receiver, index) };
                self.decref(index);
                let value = unsafe { checked(&self.api, value, "index Python object")? };
                self.convert_owned(value).map(|value| vec![value])
            }
            PythonCall::SetItem {
                receiver,
                index,
                value,
            } => {
                let receiver = self.object(receiver)?;
                let index = self.to_owned(index)?;
                let value = self.to_owned(value)?;
                // SAFETY: all references are live for the call.
                let status = unsafe { (self.api.py_object_set_item)(receiver, index, value) };
                self.decref(index);
                self.decref(value);
                self.status(status, "assign Python object item")?;
                Ok(Vec::new())
            }
            PythonCall::ContainerSnapshot { receiver, mapping } => {
                let object = self.object(receiver)?;
                // Take a shallow snapshot before conversions can reenter Python.
                // Owned snapshots stay alive while their borrowed items are read.
                if mapping {
                    if !self.is_instance(object, self.builtins.dict)? {
                        return Err(PythonError::host(
                            "TypeError",
                            "struct requires a Python dictionary",
                        ));
                    }
                    // SAFETY: the lane holds the GIL and object is a live dictionary.
                    let items = unsafe {
                        checked(
                            &self.api,
                            (self.api.py_dict_items)(object),
                            "snapshot dictionary",
                        )?
                    };
                    let result = (|| {
                        // SAFETY: PyDict_Items returns a new list of key/value tuples.
                        let n = unsafe { (self.api.py_list_size)(items) };
                        let mut values = Vec::new();
                        for i in 0..n {
                            let pair = unsafe {
                                checked(
                                    &self.api,
                                    (self.api.py_list_get_item)(items, i),
                                    "read dictionary item",
                                )?
                            };
                            values
                                .extend(self.tuple_values(pair, "read dictionary key and value")?);
                        }
                        Ok(values)
                    })();
                    self.decref(items);
                    result
                } else if self.is_instance(object, self.builtins.tuple)? {
                    self.tuple_values(object, "read tuple")
                } else if self.is_instance(object, self.builtins.list)? {
                    // SAFETY: the lane holds the GIL and object is a live list.
                    let tuple = unsafe {
                        checked(
                            &self.api,
                            (self.api.py_list_as_tuple)(object),
                            "snapshot list",
                        )?
                    };
                    let result = self.tuple_values(tuple, "read list");
                    self.decref(tuple);
                    result
                } else {
                    Err(PythonError::host(
                        "TypeError",
                        "cell requires a Python list or tuple",
                    ))
                }
            }
            PythonCall::Iterate { receiver } => {
                let receiver = self.object(receiver)?;
                // SAFETY: receiver is a live lane-owned reference.
                let iterator = unsafe { (self.api.py_object_get_iter)(receiver) };
                let iterator = unsafe { checked(&self.api, iterator, "iterate Python object")? };
                let mut values = Vec::new();
                loop {
                    // SAFETY: iterator remains live until the loop completes.
                    let item = unsafe { (self.api.py_iter_next)(iterator) };
                    if item.is_null() {
                        break;
                    }
                    values.push(self.convert_owned(item)?);
                }
                self.decref(iterator);
                // A null iterator result means exhaustion only if no error is set.
                if unsafe { (self.api.py_err_occurred)() }.is_null() {
                    Ok(values)
                } else {
                    Err(unsafe { capture_error(&self.api, "iterate Python object") })
                }
            }
            PythonCall::ExecutePersistent {
                code,
                inputs,
                outputs,
            } => self.execute(&code, inputs, outputs, self.workspace),
            PythonCall::ExecuteFile {
                path,
                arguments,
                inputs,
                outputs,
            } => self.execute_file(&path, arguments, inputs, outputs),
            PythonCall::Release { handle } => {
                if let Some(object) = self.objects.borrow_mut().remove(&handle) {
                    self.decref(object);
                }
                Ok(Vec::new())
            }
        }
    }
}
