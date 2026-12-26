use std::collections::HashSet;
use std::fmt;
use std::rc::Rc;

use runmat_gc_api::{Trace, Tracer};
use runmat_types::ClassIdentity;

use crate::{
    ExactArrayStorage, HandleRef, ObjectInstance, OutputListStorage, OwnedExactArrayValues,
    SelectedObjectClassFacts, SharedClassIdentity, SharedShape, Value,
};

#[path = "array/admission.rs"]
mod admission;
pub use admission::{ObjectArrayAdmission, ValidatedObjectArrayParts};
#[path = "array/builder.rs"]
mod builder;
pub use builder::{
    ObjectArrayBuildError, ObjectArrayBuilder, ObjectArrayElementError, ObjectArrayQuote,
};
#[path = "array/family.rs"]
mod family;
pub use family::BuiltinObjectArrayFamily;

/// A MATLAB object array with an explicit nominal class.
///
/// Storage is column-major and the shape is always explicit. Elements may be
/// value objects or handle objects. Ordinary arrays require a single concrete
/// class. A standard builtin family can admit mixed concrete value classes
/// under its common class. Scalar objects continue to use `Value::Object` and
/// `Value::HandleObject`; this type represents zero or multiple elements
/// without falling back to a cell array.
#[derive(Debug, Clone)]
pub struct ObjectArray {
    class_name: SharedClassIdentity,
    data: OutputListStorage,
    shape: SharedShape,
    // Empty-only exact products captured before slicing/deletion discards all
    // elements. Nonempty elements already own their own selected facts, so an
    // array-level copy would be redundant. Distinct old/new products of one
    // ClassIdentity remain distinct; no current-name lookup is licensed.
    selected_provenance: ExactArrayStorage<Rc<SelectedObjectClassFacts>>,
    unselected_provenance: bool,
    admitted_builtin_family: Option<BuiltinObjectArrayFamily>,
}

impl PartialEq for ObjectArray {
    fn eq(&self, other: &Self) -> bool {
        // Family admission authorizes dispatch. It is not a visible array
        // field and cannot change equality of otherwise identical values.
        self.class_name == other.class_name
            && self.data == other.data
            && self.shape == other.shape
            && self.selected_provenance == other.selected_provenance
            && self.unselected_provenance == other.unselected_provenance
    }
}

impl ObjectArray {
    /// Explicit ordinary publication retaining existing immutable storage.
    /// This validates the same class/kind invariant as the owned admission
    /// machine; it never turns an unpublished owned Vec into a hidden clone.
    pub fn from_shared_storage_unbounded(
        class_name: impl Into<SharedClassIdentity>,
        data: OutputListStorage,
        shape: SharedShape,
    ) -> Result<Self, String> {
        Self::from_shared_storage(class_name.into(), data, shape, None, |_| None)
    }

    /// Publish a builtin Layer-family array, retaining the concrete children.
    pub fn from_shared_layer_storage_unbounded(
        class_name: SharedClassIdentity,
        data: OutputListStorage,
        shape: SharedShape,
    ) -> Result<Self, String> {
        Self::from_shared_family_storage_unbounded(
            BuiltinObjectArrayFamily::Layer,
            class_name,
            data,
            shape,
        )
    }

    pub fn from_shared_family_storage_unbounded(
        family: BuiltinObjectArrayFamily,
        class_name: SharedClassIdentity,
        data: OutputListStorage,
        shape: SharedShape,
    ) -> Result<Self, String> {
        Self::from_shared_storage(class_name, data, shape, Some(family), |_| None)
    }

    /// Validate subclass handles against the selected declarations on their live targets.
    pub fn from_shared_storage_with_handles(
        class_name: SharedClassIdentity,
        data: OutputListStorage,
        shape: SharedShape,
        resolve: impl Fn(&Value) -> Option<Rc<SelectedObjectClassFacts>>,
    ) -> Result<Self, String> {
        Self::from_shared_storage(class_name, data, shape, None, resolve)
    }

    fn from_shared_storage(
        class_name: SharedClassIdentity,
        data: OutputListStorage,
        shape: SharedShape,
        family: Option<BuiltinObjectArrayFamily>,
        resolve: impl Fn(&Value) -> Option<Rc<SelectedObjectClassFacts>>,
    ) -> Result<Self, String> {
        if !data.is_shallow_clone() {
            return Err("object array requires shared slot storage".into());
        }
        if shape.len() < 2
            || shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) != Some(data.len())
        {
            return Err("object array shape differs from its element count".into());
        }
        if let Some(family) = family {
            admission::validate_builtin_family_class(family, &data, class_name.as_identity())?;
        } else {
            let mut kind = None;
            for child in &data {
                admission::validate_with_handle(
                    child,
                    class_name.as_identity(),
                    &mut kind,
                    &resolve,
                )?;
            }
        }
        Ok(Self {
            class_name,
            data,
            shape,
            selected_provenance: ExactArrayStorage::empty(),
            unselected_provenance: false,
            admitted_builtin_family: family,
        })
    }
    pub fn new(
        class_name: impl Into<SharedClassIdentity>,
        data: Vec<Value>,
        shape: Vec<usize>,
    ) -> Result<Self, String> {
        Ok(ObjectArrayAdmission::values(class_name, data, shape)?
            .finish_synchronously()?
            .into_array())
    }

    pub fn from_objects(
        class_name: impl Into<SharedClassIdentity>,
        objects: Vec<ObjectInstance>,
        shape: Vec<usize>,
    ) -> Result<Self, String> {
        Ok(ObjectArrayAdmission::objects(class_name, objects, shape)?
            .finish_synchronously()?
            .into_array())
    }

    pub fn from_handles(
        class_name: impl Into<SharedClassIdentity>,
        handles: Vec<HandleRef>,
        shape: Vec<usize>,
    ) -> Result<Self, String> {
        Ok(ObjectArrayAdmission::handles(class_name, handles, shape)?
            .finish_synchronously()?
            .into_array())
    }

    pub fn row(
        class_name: impl Into<SharedClassIdentity>,
        data: Vec<Value>,
    ) -> Result<Self, String> {
        let len = data.len();
        Self::new(class_name, data, vec![1, len])
    }

    pub fn empty(
        class_name: impl Into<SharedClassIdentity>,
        shape: Vec<usize>,
    ) -> Result<Self, String> {
        Self::new(class_name, Vec::new(), shape)
    }

    /// A slice keeps its declared array class even when it only contains a
    /// single concrete subclass. Never infer the array's methods from that leaf.
    pub fn has_subclass_elements(&self) -> bool {
        if self.is_empty() {
            return self
                .selected_provenance()
                .iter()
                .any(|facts| facts.class() != self.class_name());
        }
        self.builtin_family_for_projection().is_none()
            && self.data().iter().any(|item| match item {
                Value::Object(obj) => obj.class_name() != self.class_name(),
                Value::HandleObject(h) => h.class_name.as_identity() != self.class_name(),
                _ => false,
            })
    }

    pub fn class_name(&self) -> &ClassIdentity {
        self.class_name.as_identity()
    }

    pub fn is_builtin_layer_family(&self) -> bool {
        self.builtin_family() == Some(BuiltinObjectArrayFamily::Layer)
    }

    pub fn builtin_family(&self) -> Option<BuiltinObjectArrayFamily> {
        BuiltinObjectArrayFamily::from_root(self.class_name())
    }

    /// Admission retained from the actual family builder. A concrete empty
    /// array has no elements to authenticate its builtin receiver otherwise.
    pub fn admitted_builtin_family(&self) -> Option<BuiltinObjectArrayFamily> {
        self.admitted_builtin_family
    }

    /// Preserve the original constructor on a reshape, copy or selection.
    /// A nominal DiagnosticRecord class cannot mint a new family proof.
    pub fn builtin_family_for_projection(&self) -> Option<BuiltinObjectArrayFamily> {
        self.admitted_builtin_family.or_else(|| {
            self.builtin_family()
                .filter(|family| *family != BuiltinObjectArrayFamily::DiagnosticRecord)
        })
    }

    /// Admit a concrete builtin layer value; selected/source and handle
    /// products keep their ordinary class authority.
    pub fn builtin_layer_leaf(value: &Value) -> Option<runmat_types::StaticClassIdentity> {
        BuiltinObjectArrayFamily::Layer.leaf(value)
    }

    /// Most specific common class of the concrete slots in the flat builtin
    /// Layer hierarchy. An empty selection retains the family root.
    pub fn common_builtin_layer_class<'a>(
        values: impl IntoIterator<Item = Option<&'a Value>>,
    ) -> Option<runmat_types::StaticClassIdentity> {
        BuiltinObjectArrayFamily::Layer.common_class(values)
    }

    pub fn data(&self) -> &[Value] {
        &self.data
    }
    pub fn class_name_owner(&self) -> &SharedClassIdentity {
        &self.class_name
    }
    pub fn data_owner(&self) -> &OutputListStorage {
        &self.data
    }
    pub fn shape_owner(&self) -> &SharedShape {
        &self.shape
    }
    pub fn provenance_owner(&self) -> &ExactArrayStorage<Rc<SelectedObjectClassFacts>> {
        &self.selected_provenance
    }

    /// Replace one existing slot only when this generation is unique. Validate
    /// before mutation; no alias copy and no unchecked homogeneous-array view.
    pub fn try_replace_linear_unique(
        &mut self,
        index: usize,
        value: Value,
    ) -> Result<Value, Value> {
        if index >= self.data.len() || !self.data.is_unique() {
            return Err(value);
        }
        if let Some(family) = self
            .admitted_builtin_family
            .or_else(|| self.builtin_family())
        {
            // Provider walks and value copies may replace an existing leaf
            // payload, but changing its concrete class needs array admission.
            if family
                .leaf(&self.data[index])
                .is_none_or(|old| family.leaf(&value) != Some(old))
            {
                return Err(value);
            }
        } else {
            let mut kind = None;
            if let Some(first) = self.data.first() {
                if admission::validate_value(first, self.class_name.as_identity(), &mut kind)
                    .is_err()
                {
                    return Err(value);
                }
            }
            if admission::validate_value(&value, self.class_name.as_identity(), &mut kind).is_err()
            {
                return Err(value);
            }
        }
        Ok(std::mem::replace(
            &mut self
                .data
                .try_as_mut_slice_unique()
                .expect("checked unique object slots")[index],
            value,
        ))
    }

    pub fn selected_provenance(&self) -> &[Rc<SelectedObjectClassFacts>] {
        &self.selected_provenance
    }

    pub fn has_unselected_provenance(&self) -> bool {
        self.unselected_provenance
    }

    pub fn with_unselected_provenance(mut self) -> Self {
        if self.is_empty() {
            self.unselected_provenance = true;
        }
        self
    }

    /// Empty projections retain each constructor's declarations. A leaf can
    /// supply provenance for its own class or an authored heterogeneous base.
    pub fn accepts_selected_class(class: &ClassIdentity, facts: &SelectedObjectClassFacts) -> bool {
        if facts.class() == class {
            return true;
        }
        let mixin = runmat_types::standard::MIXIN_HETEROGENEOUS.owned();
        class != &mixin
            && facts.declarations().inherits_from(facts.class(), class)
            && facts.declarations().inherits_from(class, &mixin)
    }

    pub fn with_selected_provenance_unbounded(
        mut self,
        provenance: impl IntoIterator<Item = Rc<SelectedObjectClassFacts>>,
    ) -> Result<Self, String> {
        let mut provenance_values = self.selected_provenance.iter().cloned().collect::<Vec<_>>();
        let mut seen = self
            .selected_provenance
            .iter()
            .map(Rc::as_ptr)
            .collect::<HashSet<_>>();
        for facts in provenance {
            if self.admitted_builtin_family.is_some()
                || self.builtin_family().is_some()
                || !Self::accepts_selected_class(self.class_name.as_identity(), &facts)
            {
                return Err("object-array selected product has a different class".into());
            }
            if !self.is_empty() {
                // The element itself is the authority until an empty-result
                // frontier captures its facts. Never duplicate that Rc here.
                continue;
            }
            if seen.insert(Rc::as_ptr(&facts)) {
                provenance_values.push(facts);
            }
        }
        self.selected_provenance = ExactArrayStorage::shared_unbounded(provenance_values);
        Ok(self)
    }

    /// Preserve a unique physical slot allocation and its retained claim.
    pub fn try_into_values(self) -> Result<OwnedExactArrayValues<Value>, Self> {
        let Self {
            class_name,
            data,
            shape,
            selected_provenance,
            unselected_provenance,
            admitted_builtin_family,
        } = self;
        match data.try_into_owned() {
            Ok(data) => Ok(data),
            Err(data) => Err(Self {
                class_name,
                data,
                shape,
                selected_provenance,
                unselected_provenance,
                admitted_builtin_family,
            }),
        }
    }
    /// Explicit ordinary materialization. Managed consumers construct admitted
    /// successor slots or retain data_owner; aliases never copy implicitly.
    pub fn into_data_unbounded(self) -> Vec<Value> {
        match self.data.try_into_owned() {
            Ok(values) => match values.try_into_unbounded_vec() {
                Ok(values) => values,
                Err(values) => values.into_iter().collect(),
            },
            Err(data) => data.iter().cloned().collect(),
        }
    }

    pub fn reshape_preserving_provenance_unbounded(
        self,
        shape: Vec<usize>,
    ) -> Result<Self, String> {
        self.try_with_shape(shape.into())
    }
    /// Replace only an already-owned shape, without allocating or copying any
    /// element/provenance slots. The runtime supplies admitted metadata.
    pub fn try_with_shape(mut self, shape: SharedShape) -> Result<Self, String> {
        let expected = shape
            .iter()
            .try_fold(1usize, |length, axis| length.checked_mul(*axis))
            .ok_or("object array shape overflows addressable storage")?;
        if shape.len() < 2 || expected != self.data.len() {
            return Err("object array shape differs from its element count".into());
        }
        self.shape = shape;
        Ok(self)
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn get_linear(&self, index: usize) -> Option<&Value> {
        self.data.get(index)
    }

    pub fn select_linear_unbounded(
        &self,
        indices: &[usize],
        shape: Vec<usize>,
    ) -> Result<Self, String> {
        let data = indices
            .iter()
            .map(|index| {
                self.data
                    .get(*index)
                    .cloned()
                    .ok_or_else(|| format!("object array index {} is out of bounds", index + 1))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let selected = if let Some(family) = self.builtin_family_for_projection() {
            let class = if data.is_empty() {
                family
                    .leaf_class(self.class_name())
                    .unwrap_or(family.root())
            } else {
                family
                    .common_class(data.iter().map(Some))
                    .ok_or("object array contains a value outside its builtin class family")?
            };
            Self::from_shared_family_storage_unbounded(
                family,
                class.owned().into(),
                OutputListStorage::shared_unbounded(data),
                shape.into(),
            )?
        } else {
            Self::new(self.class_name.clone(), data, shape)?
        };
        if selected.is_empty() {
            let selected = selected
                .with_selected_provenance_unbounded(self.selected_provenance.iter().cloned())?;
            Ok(if self.unselected_provenance {
                selected.with_unselected_provenance()
            } else {
                selected
            })
        } else {
            Ok(selected)
        }
    }
}

impl Trace for ObjectArray {
    fn trace(&self, tracer: &mut dyn Tracer) {
        for value in &self.data {
            value.trace(tracer);
        }
    }
}

impl fmt::Display for ObjectArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (axis, dimension) in self.shape.iter().enumerate() {
            if axis != 0 {
                f.write_str("x")?;
            }
            write!(f, "{dimension}")?;
        }
        write!(f, " {} array", self.class_name)
    }
}

#[cfg(test)]
mod tests {
    use super::ObjectArray;
    use crate::{ObjectInstance, Value};

    #[test]
    fn validates_homogeneous_column_major_storage() {
        let values = vec![
            Value::Object(ObjectInstance::new("pkg.Result")),
            Value::Object(ObjectInstance::new("pkg.Result")),
        ];
        let array = ObjectArray::new("pkg.Result", values, vec![1, 2]).unwrap();
        assert_eq!(array.shape(), &[1, 2]);
        assert_eq!(array.len(), 2);
        assert_eq!(array.class_name().display_name(), "pkg.Result");
    }

    #[test]
    fn original_generation_aliases_retain_slots_shape_and_unique_validation() {
        let values = vec![Value::Object(ObjectInstance::new("A"))];
        let slots = values.as_ptr();
        let shape = vec![1, 1];
        let dimensions = shape.as_ptr();
        let mut array = ObjectArray::new("A", values, shape).unwrap();
        assert_eq!(array.data().as_ptr(), slots);
        assert_eq!(array.shape().as_ptr(), dimensions);
        let alias = array.clone();
        assert_eq!(alias.data().as_ptr(), slots);
        assert_eq!(alias.shape().as_ptr(), dimensions);
        assert!(array
            .try_replace_linear_unique(0, Value::Object(ObjectInstance::new("A")))
            .is_err());
        drop(alias);
        assert!(array
            .try_replace_linear_unique(0, Value::Object(ObjectInstance::new("B")))
            .is_err());
        assert_eq!(array.data().as_ptr(), slots);
        assert!(array
            .try_replace_linear_unique(0, Value::Object(ObjectInstance::new("A")))
            .is_ok());
    }

    #[test]
    fn rejects_mixed_classes_and_shape_mismatch() {
        let mixed = vec![
            Value::Object(ObjectInstance::new("A")),
            Value::Object(ObjectInstance::new("B")),
        ];
        assert!(ObjectArray::new("A", mixed, vec![1, 2]).is_err());
        assert!(ObjectArray::new(
            "A",
            vec![Value::Object(ObjectInstance::new("A"))],
            vec![1, 2]
        )
        .is_err());
    }
}
