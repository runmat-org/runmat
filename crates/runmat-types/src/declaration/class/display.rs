//! Borrowed display facts from the actual normalized declaration owner.
//! This view grants no property-read, callable, source-loading or console authority.

use super::{
    ClassDeclaration, ClassKind, ExternalClassDeclaration, MemberAccess, MemberName,
    PropertyAttributes, QualifiedName, SemanticAttribute,
};

/// Inline facts projected from one ordered declaration. Known order does not
/// establish visibility: older canonical declarations may omit Hidden.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PropertyDisplayFacts {
    pub declaration_index: usize,
    pub is_hidden: Option<bool>,
}

#[derive(Clone, Copy, Debug)]
pub enum ClassDisplayDeclarationView<'a> {
    Local(&'a ClassDeclaration),
    External(&'a ExternalClassDeclaration),
}

impl ClassDeclaration {
    pub fn display_declaration(&self) -> ClassDisplayDeclarationView<'_> {
        ClassDisplayDeclarationView::Local(self)
    }
}

impl ExternalClassDeclaration {
    pub fn display_declaration(&self) -> ClassDisplayDeclarationView<'_> {
        ClassDisplayDeclarationView::External(self)
    }
}

impl<'a> ClassDisplayDeclarationView<'a> {
    pub fn name(self) -> &'a QualifiedName {
        match self {
            Self::Local(class) => &class.name,
            Self::External(class) => &class.name,
        }
    }

    /// The declared kind is not a substitute for resolving inherited handle
    /// identity through the exact selected ancestry owner.
    pub fn declared_kind(self) -> ClassKind {
        match self {
            Self::Local(class) => class.kind,
            Self::External(class) => class.kind,
        }
    }

    /// Yield only this declaration's properties, in its definition order.
    /// Inheritance, dynamic properties and scalar getter evaluation belong to
    /// the selected receiver owner, not this metadata view.
    pub fn declared_properties(
        self,
    ) -> impl ExactSizeIterator<Item = DisplayPropertyDeclarationView<'a>> + DoubleEndedIterator + Clone
    {
        match self {
            Self::Local(class) => DeclaredProperties::Local(class.properties.iter()),
            Self::External(class) => DeclaredProperties::External(class.properties.iter()),
        }
    }
}

#[derive(Clone)]
enum DeclaredProperties<'a> {
    Local(std::slice::Iter<'a, super::PropertyDeclaration>),
    External(std::slice::Iter<'a, super::ExternalPropertyDeclaration>),
}

impl<'a> Iterator for DeclaredProperties<'a> {
    type Item = DisplayPropertyDeclarationView<'a>;
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Local(properties) => properties.next().map(local_property),
            Self::External(properties) => properties.next().map(external_property),
        }
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.len(), Some(self.len()))
    }
}
impl DoubleEndedIterator for DeclaredProperties<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        match self {
            Self::Local(properties) => properties.next_back().map(local_property),
            Self::External(properties) => properties.next_back().map(external_property),
        }
    }
}
impl ExactSizeIterator for DeclaredProperties<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Local(properties) => properties.len(),
            Self::External(properties) => properties.len(),
        }
    }
}
fn local_property(property: &super::PropertyDeclaration) -> DisplayPropertyDeclarationView<'_> {
    DisplayPropertyDeclarationView {
        name: &property.name,
        attributes: &property.attributes,
        declared_attributes: Some(&property.declared_attributes),
    }
}
fn external_property(
    property: &super::ExternalPropertyDeclaration,
) -> DisplayPropertyDeclarationView<'_> {
    DisplayPropertyDeclarationView {
        name: &property.name,
        attributes: &property.attributes,
        declared_attributes: None,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DisplayPropertyDeclarationView<'a> {
    name: &'a MemberName,
    attributes: &'a PropertyAttributes,
    declared_attributes: Option<&'a [SemanticAttribute]>,
}

impl<'a> DisplayPropertyDeclarationView<'a> {
    pub fn name(self) -> &'a MemberName {
        self.name
    }
    pub fn attributes(self) -> &'a PropertyAttributes {
        self.attributes
    }

    /// External normalized declarations do not carry original semantic
    /// attributes. Absence must not be interpreted as proof about Abstract.
    pub fn declared_attributes(self) -> Option<&'a [SemanticAttribute]> {
        self.declared_attributes
    }

    /// The documented visibility predicate. This does not certify inheritance,
    /// abstract-property exclusion, completeness or the availability of a value.
    pub fn has_public_nonhidden_get(self) -> bool {
        self.attributes.get_access == MemberAccess::Public && !self.attributes.is_hidden
    }
}
