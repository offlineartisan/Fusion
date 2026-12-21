//! Stationary gyroscope bias estimation matching `FusionBias.{h,c}`.

use crate::math::{
    FUSION_VECTOR_ZERO, FusionVector, fusion_vector_add, fusion_vector_scale,
    fusion_vector_subtract,
};
use std::f32::consts::PI;

const CUTOFF_FREQUENCY: f32 = 0.02_f32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FusionBiasSettings {
    pub sample_rate: f32,
    pub stationary_threshold: f32,
    pub stationary_period: f32,
}

impl Default for FusionBiasSettings {
    fn default() -> Self {
        Self {
            sample_rate: 100.0_f32,
            stationary_threshold: 3.0_f32,
            stationary_period: 3.0_f32,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FusionBias {
    pub settings: FusionBiasSettings,
    pub filter_coefficient: f32,
    pub timeout: u32,
    pub timer: u32,
    pub offset: FusionVector,
}

impl Default for FusionBias {
    fn default() -> Self {
        Self::new()
    }
}

impl FusionBias {
    pub fn new() -> Self {
        let mut bias = Self {
            settings: FusionBiasSettings::default(),
            filter_coefficient: 0.0,
            timeout: 0,
            timer: 0,
            offset: FUSION_VECTOR_ZERO,
        };
        bias.set_settings(FusionBiasSettings::default());
        bias
    }

    pub fn set_settings(&mut self, settings: FusionBiasSettings) {
        self.settings = settings;
        self.filter_coefficient =
            ((2.0_f32 * PI) * CUTOFF_FREQUENCY) * (1.0_f32 / self.settings.sample_rate);
        self.timeout = (self.settings.stationary_period * self.settings.sample_rate) as u32;
    }

    #[inline]
    pub fn update(&mut self, gyroscope: FusionVector) -> FusionVector {
        let gyroscope = fusion_vector_subtract(gyroscope, self.offset);

        if (gyroscope.x.abs() > self.settings.stationary_threshold)
            || (gyroscope.y.abs() > self.settings.stationary_threshold)
            || (gyroscope.z.abs() > self.settings.stationary_threshold)
        {
            self.timer = 0;
            return gyroscope;
        }

        if self.timer < self.timeout {
            self.timer += 1;
            return gyroscope;
        }

        self.offset = fusion_vector_add(
            self.offset,
            fusion_vector_scale(gyroscope, self.filter_coefficient),
        );
        gyroscope
    }

    #[inline]
    pub fn offset(&self) -> FusionVector {
        self.offset
    }

    #[inline]
    pub fn set_offset(&mut self, offset: FusionVector) {
        self.offset = offset;
    }
}
