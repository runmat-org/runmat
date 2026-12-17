pub mod boundary;
pub mod boundary_face;
pub mod element_rigidity;
pub mod face_orthogonality;
pub mod predicate;
pub mod spatial_index;
pub mod tet10_element;
pub mod tolerance;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElementQuality {
    pub element_id: String,
    pub scaled_jacobian: f64,
    #[serde(default)]
    pub exact_scaled_jacobian: f64,
    pub aspect_ratio: f64,
    pub volume_m3: f64,
}
