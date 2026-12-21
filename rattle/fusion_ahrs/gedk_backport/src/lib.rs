//! Pure-Rust GEDK port of `xioTechnologies/Fusion` (AHRS, gyro bias, compass, quaternion math).

pub mod ahrs;
pub mod bias;
pub mod compass;
pub mod convention;
pub mod math;
pub mod model;
pub mod pipeline;
#[cfg(feature = "rattle")]
pub mod rattle;
pub mod remap;

pub use ahrs::{FusionAhrs, FusionAhrsFlags, FusionAhrsInternalStates, FusionAhrsSettings};
pub use bias::{FusionBias, FusionBiasSettings};
pub use compass::fusion_compass;
pub use convention::FusionConvention;
pub use math::{
    FUSION_EULER_ZERO, FUSION_MATRIX_IDENTITY, FUSION_QUATERNION_IDENTITY, FUSION_VECTOR_ONES,
    FUSION_VECTOR_ZERO, FusionEuler, FusionMatrix, FusionQuaternion, FusionVector,
};
pub use model::{fusion_model_inertial, fusion_model_magnetic};
pub use pipeline::{FusionPipeline, FusionPipelineBank8};
pub use remap::{FusionRemapAlignment, fusion_remap};

/// Verify headless GEDK crate linkage without pulling in any GUI backend.
pub fn gedk_runtime_probe() -> gedk::geometry::Size<gedk::Pixels> {
    gedk::geometry::Size::new(gedk::Pixels(100.0), gedk::Pixels(27.0))
}
