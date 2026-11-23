//! Hidden dispatch targets for TestRunnerPlugin storeIn and retrieveFrom.
use super::{entry, inference, EntryDefinition};
use crate::*;
use runmat_types::EffectKind;

pub const STAGED_TEST_PLUGIN_STORE: &str = "__runmat_test_plugin_store_in__";
pub const STAGED_TEST_PLUGIN_RETRIEVE: &str = "__runmat_test_plugin_retrieve_from__";
const BUFFER_PLUGIN: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "plugin",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The original selected authored plugin instance.",
};
const BUFFER: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "buffer",
    description: "The original selected group communication buffer.",
    ..BUFFER_PLUGIN
};
const BUFFER_VALUE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "value",
    description: "One value stored in the selected group buffer.",
    ..BUFFER_PLUGIN
};
const BUFFER_KEY: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "DefaultData",
    description: "Fallback option for an unwritten selected group buffer.",
    ..BUFFER_PLUGIN
};
const BUFFER_STORE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "plugin.storeIn(buffer,value)",
        inputs: &[BUFFER_PLUGIN, BUFFER, BUFFER_VALUE],
        outputs: &[],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::HiddenInternal,
    errors: &[],
};
const BUFFER_RETRIEVE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "value = plugin.retrieveFrom(buffer)",
            inputs: &[BUFFER_PLUGIN, BUFFER],
            outputs: &[BUFFER_VALUE],
        },
        BuiltinSignatureDescriptor {
            label: "value = plugin.retrieveFrom(buffer,DefaultData=value)",
            inputs: &[BUFFER_PLUGIN, BUFFER, BUFFER_KEY, BUFFER_VALUE],
            outputs: &[BUFFER_VALUE],
        },
    ],
    ..BUFFER_STORE_DESCRIPTOR
};
pub(super) const BUFFER_STORE: BuiltinCatalogEntry = entry(EntryDefinition {
    name: STAGED_TEST_PLUGIN_STORE,
    docs: STORE_DOCS,
    descriptor: &BUFFER_STORE_DESCRIPTOR,
    infer: inference::buffer_store,
    async_behavior: BuiltinAsyncBehavior::NeverSuspends,
    purity: BuiltinPurity::Impure,
    effects: &[EffectKind::EnvironmentWrite, EffectKind::MayThrow],
    capabilities: &[],
});
pub(super) const BUFFER_RETRIEVE: BuiltinCatalogEntry = entry(EntryDefinition {
    name: STAGED_TEST_PLUGIN_RETRIEVE,
    docs: RETRIEVE_DOCS,
    descriptor: &BUFFER_RETRIEVE_DESCRIPTOR,
    infer: inference::buffer_retrieve,
    async_behavior: BuiltinAsyncBehavior::NeverSuspends,
    purity: BuiltinPurity::DeterministicReadOnly,
    effects: &[EffectKind::EnvironmentRead, EffectKind::MayThrow],
    capabilities: &[],
});


const fn docs(
    title: &'static str,
    summary: &'static str,
    sections: &'static [BuiltinDocumentationSection],
    links: &'static [BuiltinDocumentationLink],
) -> BuiltinDocumentation {
    BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some(title),
        slug: Some(title),
        summary,
        description: summary,
        keywords: &["test", "plugin", "TestRunnerPlugin", "communication buffer"],
        related: &["matlab.unittest.TestRunner.addPlugin"],
        sections,
        examples: &[],
        example_exemption: Some("The method runs only inside an authored TestRunnerPlugin while a parallel test group is running; the testrunner group fixtures cover it."),
        faqs: &[],
        links,
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink { label: "Implementation", target: BuiltinDocumentationLinkTarget::Source("crates/runmat-runtime/src/testing/run_test_hook.rs") }],
            verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Selected plugin group buffers", location: "testing::suite_plugin_data" }],
            notes: &[],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Partial),
    }
}
const STORE_DOCS: BuiltinDocumentation = docs(
    "matlab.unittest.plugins.TestRunnerPlugin.storeIn",
    "Store a value in a test group's communication buffer from a plugin running on a worker.",
    &[BuiltinDocumentationSection { heading: "Share data between plugin phases", paragraphs: &["Call plugin.storeIn(buffer,value) inside runTestSuite on a parallel worker. The client reads the value with retrieveFrom in reportFinalizedSuite for the same group."] }],
    &[BuiltinDocumentationLink { label: "MATLAB storeIn", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.plugins.testrunnerplugin.storein.html") }],
);
const RETRIEVE_DOCS: BuiltinDocumentation = docs(
    "matlab.unittest.plugins.TestRunnerPlugin.retrieveFrom",
    "Read the value a worker stored in a test group's communication buffer.",
    &[BuiltinDocumentationSection { heading: "Share data between plugin phases", paragraphs: &["Call value = plugin.retrieveFrom(buffer) in reportFinalizedSuite. With DefaultData=value, an unwritten buffer returns that value instead of raising an error."] }],
    &[BuiltinDocumentationLink { label: "MATLAB retrieveFrom", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.plugins.testrunnerplugin.retrievefrom.html") }],
);
