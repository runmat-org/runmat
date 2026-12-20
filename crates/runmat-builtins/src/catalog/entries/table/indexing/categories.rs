use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::{
    standard, CallInference, CallRequest, NumericClass, NumericDomain, NumericFact, ObjectFact,
    ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CategoryOperation {
    Count,
    Reorder,
    Rename,
    Merge,
    Remove,
    Add,
}

impl CategoryOperation {
    pub fn accepts(self, count: usize, position: Option<&str>) -> bool {
        self.entry()
            .descriptor
            .signatures
            .iter()
            .any(|form| form.inputs.len() == count)
            && (self != Self::Add
                || count != 4
                || position.is_none_or(|s| {
                    s.eq_ignore_ascii_case("before") || s.eq_ignore_ascii_case("after")
                }))
    }

    pub(super) fn infer(self, request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
        let mut diagnostics = Vec::new();
        let position = request.literals.literal_string_at(2);
        if !self.accepts(request.arguments.len(), position.as_deref()) {
            diagnostics.push(argument_error(
                "RM-CATEGORY-FORM",
                "invalid categorical call form",
                0,
            ));
        }
        if let Some(input) = request.arguments.first() {
            let admissible = match &input.kind {
                ValueKindFact::Unknown => true,
                ValueKindFact::Object(obj) => obj
                    .runtime_class
                    .as_ref()
                    .is_none_or(|class| class == &standard::CATEGORICAL.owned()),
                _ => false,
            };
            if !admissible {
                diagnostics.push(argument_error(
                    "RM-CATEGORY-INPUT",
                    "expected a categorical array",
                    0,
                ));
            }
        }
        for (index, input) in request.arguments.iter().enumerate().skip(1) {
            let valid = match &input.kind {
                ValueKindFact::Unknown => true,
                ValueKindFact::Numeric(n) => {
                    n.domain == NumericDomain::Real
                        && (self == Self::Reorder
                            || (self == Self::Count && !input.shape.is_definitely_nonscalar()))
                }
                ValueKindFact::Character | ValueKindFact::Cell(_) | ValueKindFact::String => {
                    self != Self::Count
                }
                ValueKindFact::Object(_) => self != Self::Count,
                _ => false,
            };
            if !valid {
                diagnostics.push(argument_error(
                    "RM-CATEGORY-ARGUMENT",
                    "invalid category argument",
                    index,
                ));
            }
        }
        let output = if self == Self::Count {
            ValueFact::proven(
                ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                }),
                ShapeFact::Unknown,
                StorageFact::Dense,
            )
        } else {
            ValueFact::proven(
                ValueKindFact::Object(ObjectFact {
                    class: None,
                    runtime_class: Some(standard::CATEGORICAL.owned()),
                    properties: Default::default(),
                    properties_complete: false,
                    handle_semantics: Some(false),
                }),
                request
                    .arguments
                    .first()
                    .map_or(ShapeFact::Unknown, |a| a.shape.clone()),
                StorageFact::Opaque,
            )
        };
        finish_fixed(entry, request, output, diagnostics)
    }
}

const fn param(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}
const A: BuiltinParamDescriptor = param("A", "Categorical input array.");
const OLD: BuiltinParamDescriptor = param("oldcats", "Categories to edit.");
const NEW: BuiltinParamDescriptor = param("newcats", "New category names.");
const UPDATED: BuiltinParamDescriptor = param(
    "B",
    "Categorical array with the input size and updated categories.",
);
const COUNTS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::NumericArray,
    ..param("N", "Counts in category order.")
};

macro_rules! operations {
    ($($variant:ident, $id:ident, $name:literal, $summary:literal, $behavior:literal, $program:literal, $verify:literal, $out:ident, [$($label:literal => [$($arg:expr),*]),+];)+) => {
        impl CategoryOperation {
            pub(super) fn entry(self)->&'static BuiltinCatalogEntry {
                match self {$(Self::$variant=> &$id,)+}
            }
        }
        $(pub(super) const $id:BuiltinCatalogEntry=super::entry(
            BuiltinCatalogProvenance::new(file!(),module_path!()),$name,
            BuiltinDocumentation{
                authority:BuiltinDocumentationAuthority::Catalog,title:Some($name),slug:Some($name),
                summary:$summary,description:$behavior,keywords:&["categorical","categories"], related:&["categorical","categories"],
                sections:&[BuiltinDocumentationSection{heading:"Undefined values",paragraphs:&["Undefined observations have no category. They remain undefined after edits and contribute no counts."]}],
                examples:&[BuiltinExample{id:$name,title:$summary,program:concat!("A = categorical({'b','a','b'},{'a','b','c'}); ",$program),display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Portable,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:$verify}}],
                introduced:None,status:None,example_exemption:None,faqs:&[],media:&[],links:&[BuiltinDocumentationLink{label:"MathWorks reference",target:BuiltinDocumentationLinkTarget::External(concat!("https://www.mathworks.com/help/matlab/ref/categorical.",$name,".html"))}],
                evidence:BuiltinDocumentationEvidence{implementation:&[BuiltinDocumentationLink{label:"Category dictionary operations",target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/containers/categorical/levels.rs")}],verification:&[BuiltinEvidenceReference{kind:BuiltinEvidenceKind::UnitTest,label:"Category counts and edits",location:"crates/runmat-runtime/src/builtins/table/tests.rs"}],notes:&[]},
            },
            &BuiltinDescriptor{signatures:&[$(BuiltinSignatureDescriptor{label:$label,inputs:&[A,$($arg),*],outputs:&[$out]}),+],output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public,errors:&[super::super::shared::TABLE_ERROR_INVALID_ARGUMENT,super::super::shared::TABLE_ERROR_INVALID_VARIABLE]},
            |request,entry|CategoryOperation::$variant.infer(request,entry),false,&[]
        );)+
    };
}
operations! {
 Count, COUNTCATS_ENTRY,"countcats","Count observations in each category.","Count along dim or the first nonsingleton dimension. Unused categories have count zero.","N = countcats(A);","assert(isequal(N,[1 2 0]));",COUNTS,["N = countcats(A)"=>[],"N = countcats(A,dim)"=>[param("dim","Positive integer dimension.")]];
 Reorder, REORDERCATS_ENTRY,"reordercats","Change category order.","Sort names or specify a permutation by name or index. Ordinal comparisons use the new order.","B = reordercats(A,[2 1 3]);","assert(isequal(categories(B),{'b';'a';'c'}));",UPDATED,["B = reordercats(A)"=>[],"B = reordercats(A,neworder)"=>[param("neworder","Permutation of names or indices.")]];
 Rename, RENAMECATS_ENTRY,"renamecats","Rename categories.","Supply one new name per category or one per selected category. Each resulting name must be unique.","B = renamecats(A,'b','blue');","assert(isequal(categories(B),{'a';'blue';'c'}));",UPDATED,["B = renamecats(A,newnames)"=>[NEW],"B = renamecats(A,oldnames,newnames)"=>[OLD,NEW]];
 Merge, MERGECATS_ENTRY,"mergecats","Combine categories.","Merge consecutive ordinal categories or any subset of unordered categories. The first selected name is the default label.","B = mergecats(A,{'a','b'},'ab');","assert(isequal(countcats(B),[3 0]));",UPDATED,["B = mergecats(A,oldcats)"=>[OLD],"B = mergecats(A,oldcats,newcat)"=>[OLD,param("newcat","One replacement name.")]];
 Remove, REMOVECATS_ENTRY,"removecats","Remove categories.","Remove unused categories by default. Removing a named category makes its observations undefined.","B = removecats(A);","assert(isequal(categories(B),{'a';'b'}));",UPDATED,["B = removecats(A)"=>[],"B = removecats(A,oldcats)"=>[OLD]];
 Add, ADDCATS_ENTRY,"addcats","Insert new categories.","Append names or specify the category before or after which to insert them. Ordinal arrays require a position.","B = addcats(A,'d','Before','b');","assert(isequal(categories(B),{'a';'d';'b';'c'}));",UPDATED,["B = addcats(A,newcats)"=>[NEW],"B = addcats(A,newcats,Before=catname)"=>[NEW,param("Before","Insert before."),param("catname","Existing category.")],"B = addcats(A,newcats,After=catname)"=>[NEW,param("After","Insert after."),param("catname","Existing category.")]];
}
