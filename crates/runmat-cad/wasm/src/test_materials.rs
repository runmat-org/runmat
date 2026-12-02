//! The project `materials.module` the unit tests' parts import their materials from
//! (`import { aluminum } from "./materials.module"` in a file under `/p`).

use crate::runtime::Files;

/// The module's path.
pub(crate) const PATH: &str = "/p/materials.module";

/// The materials the tests name, with the densities the removed material table gave them, and
/// `unobtainium` with none.
pub(crate) const TEXT: &str = "material aluminum = {\n    mass_density = 2700 kg/m^3\n}\n\nmaterial aluminum_6061 = {\n    mass_density = 2700 kg/m^3\n}\n\nmaterial aluminum_6061_t6 = {\n    mass_density = 2700 kg/m^3\n}\n\nmaterial steel = {\n    mass_density = 7850 kg/m^3\n}\n\nmaterial S235 = {\n    mass_density = 7850 kg/m^3\n}\n\nmaterial s235 = {\n    mass_density = 7850 kg/m^3\n}\n\nmaterial al_6061 = {\n    mass_density = 2700 kg/m^3\n}\n\nmaterial glass = {\n    mass_density = 2500 kg/m^3\n}\n\nmaterial glass_filled_nylon = {\n    mass_density = 1360 kg/m^3\n}\n\nmaterial unobtainium = {}\n";

/// The host's files with only the module.
pub(crate) fn files() -> Files {
    Files::from([(PATH.to_owned(), TEXT.to_owned())])
}

/// `files` with the module added.
pub(crate) fn with(mut files: Files) -> Files {
    files.insert(PATH.to_owned(), TEXT.to_owned());
    files
}
