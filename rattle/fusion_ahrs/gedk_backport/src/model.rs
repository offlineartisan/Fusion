//! Sensor calibration models matching `FusionModel.h`.

use crate::math::{
    FusionMatrix, FusionVector, fusion_matrix_multiply, fusion_vector_hadamard,
    fusion_vector_subtract,
};

#[inline]
pub fn fusion_model_inertial(
    uncalibrated: FusionVector,
    misalignment: FusionMatrix,
    sensitivity: FusionVector,
    offset: FusionVector,
) -> FusionVector {
    fusion_matrix_multiply(
        misalignment,
        fusion_vector_hadamard(sensitivity, fusion_vector_subtract(uncalibrated, offset)),
    )
}

#[inline]
pub fn fusion_model_magnetic(
    uncalibrated: FusionVector,
    soft_iron_matrix: FusionMatrix,
    hard_iron_offset: FusionVector,
) -> FusionVector {
    fusion_matrix_multiply(
        soft_iron_matrix,
        fusion_vector_subtract(uncalibrated, hard_iron_offset),
    )
}
