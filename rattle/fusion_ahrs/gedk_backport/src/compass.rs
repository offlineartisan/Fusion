//! Tilt-compensated compass matching `FusionCompass.{h,c}`.

use crate::convention::FusionConvention;
use crate::math::{
    FusionVector, fusion_radians_to_degrees, fusion_vector_cross, fusion_vector_normalise,
    fusion_vector_scale,
};

#[inline]
pub fn fusion_compass(
    accelerometer: FusionVector,
    magnetometer: FusionVector,
    convention: FusionConvention,
) -> f32 {
    match convention {
        FusionConvention::Nwu => {
            let west = fusion_vector_normalise(fusion_vector_cross(accelerometer, magnetometer));
            let north = fusion_vector_normalise(fusion_vector_cross(west, accelerometer));
            fusion_radians_to_degrees(west.x.atan2(north.x))
        }
        FusionConvention::Enu => {
            let west = fusion_vector_normalise(fusion_vector_cross(accelerometer, magnetometer));
            let north = fusion_vector_normalise(fusion_vector_cross(west, accelerometer));
            let east = fusion_vector_scale(west, -1.0_f32);
            fusion_radians_to_degrees(north.x.atan2(east.x))
        }
        FusionConvention::Ned => {
            let up = fusion_vector_scale(accelerometer, -1.0_f32);
            let west = fusion_vector_normalise(fusion_vector_cross(up, magnetometer));
            let north = fusion_vector_normalise(fusion_vector_cross(west, up));
            fusion_radians_to_degrees(west.x.atan2(north.x))
        }
    }
}
