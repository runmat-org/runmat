use crate::{BuiltinExtensionDescriptor, BuiltinExtensionMode};

pub const FIELDNAMES_OBJECT_FAMILY_EXTENSION: BuiltinExtensionDescriptor =
    BuiltinExtensionDescriptor {
        id: "fieldnames-object-family",
        mode: BuiltinExtensionMode::RunMatOnly,
        description: "RunMat extends fieldnames with dynamic storage and listener metadata",
        error_identifier: Some("RunMat:compatibility:FieldnamesObjectFamilyExtension"),
    };

pub const FIELDNAMES_EXTENSIONS: &[BuiltinExtensionDescriptor] =
    &[FIELDNAMES_OBJECT_FAMILY_EXTENSION];
