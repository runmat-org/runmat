//! `load { structural.pressure { target = …  value = … } }` and `pressure on <target> = <value>`
//! are the two documented ways to write a structural pressure. Both lower to the same pressure
//! excitation, which the structural load compiler applies. Neither becomes a model boundary
//! operator, which no structural solver reads.
pub mod support;
use runmat_analysis_core::{AuthoredExcitationKind, AuthoredModel};
use runmat_analysis_language::*;
use support::{source_module, TestHost};

const MATERIALS: &str = "material laminate = {
    mass_density = 1850 kg/m^3
    elastic = { youngs_modulus = 20 GPa, poisson_ratio = 0.18 }
}
";

const STUDY: &str = r#"
import { laminate } from "./materials.module"
geometry plate {
    file = "./geometry/plate.step"
    units = mm
    region body : solid { select name "plate"; expect exactly_one }
    region anchors : face { select name "anchors"; expect one_or_more }
    region surface : face { select name "surface"; expect exactly_one }
}
mesh plate on geometry.plate {
    tetrahedra {
        order = quadratic
        target_size = 1 mm
    }
}
model supported {
    assign material.laminate to geometry.plate.region.body
    constraint mounting {
        structural.fixed { target = geometry.plate.region.anchors }
    }
    load fixture {
        LOAD
    }
}
study screen {
    geometry = geometry.plate
    mesh = mesh.plate
    model = model.supported
    analysis bend { structural static {} }
    output peak = max(magnitude(analysis.bend.field.node.displacement), over = geometry.plate.region.body)
}
"#;

const BLOCK: &str = "structural.pressure {
            target = geometry.plate.region.surface
            value = 1 kPa
        }";
const DIRECT: &str = "pressure on geometry.plate.region.surface = 1 kPa";

fn realize(load: &str) -> AuthoredModel {
    let host = TestHost::default()
        .with_materials(MATERIALS)
        .with_named_geometry(
            "project/geometry/plate.step",
            9,
            &[("solid", "plate"), ("face", "anchors"), ("face", "surface")],
        );
    let checked = FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", &STUDY.replace("LOAD", load), 1),
        },
    });
    assert!(checked.is_valid(), "{:#?}", checked.diagnostics);
    let resolved = checked.resolve_study("project/main.fea", "screen").unwrap();
    resolved
        .study
        .realize_with_models(&resolved.models, &resolved.geometry, &[])
        .unwrap()
        .model
}

#[test]
fn structural_pressure_block_lowers_to_the_pressure_excitation() {
    let block = realize(BLOCK);
    assert!(
        block.boundaries.is_empty(),
        "structural.pressure became a boundary operator: {:#?}",
        block.boundaries
    );
    let [excitation] = block.excitations.as_slice() else {
        panic!("expected one excitation, got {:#?}", block.excitations);
    };
    assert_eq!(excitation.kind, AuthoredExcitationKind::Pressure);
    assert_eq!(excitation.excitation_id, "load.fixture");
    let direct = realize(DIRECT);
    assert_eq!(block.excitations, direct.excitations);
    assert_eq!(block.signals, direct.signals);
    assert_eq!(block.excitation_cases, direct.excitation_cases);
}
