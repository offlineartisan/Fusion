//! Revised Madgwick AHRS matching `FusionAhrs.{h,c}`.

use crate::convention::FusionConvention;
use crate::math::{
    FUSION_QUATERNION_IDENTITY, FUSION_VECTOR_ZERO, FusionQuaternion, FusionVector, fusion_arc_sin,
    fusion_degrees_to_radians, fusion_quaternion_add, fusion_quaternion_normalise,
    fusion_quaternion_product, fusion_quaternion_vector_product, fusion_radians_to_degrees,
    fusion_vector_add, fusion_vector_cross, fusion_vector_dot, fusion_vector_is_zero,
    fusion_vector_norm, fusion_vector_norm_squared, fusion_vector_normalise, fusion_vector_scale,
    fusion_vector_subtract,
};

const INITIAL_STARTUP_GAIN: f32 = 10.0_f32;
const STARTUP_PERIOD: f32 = 3.0_f32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FusionAhrsSettings {
    pub sample_rate: f32,
    pub convention: FusionConvention,
    pub gain: f32,
    pub gyroscope_range: f32,
    pub acceleration_rejection: f32,
    pub magnetic_rejection: f32,
    pub rejection_timeout: f32,
}

impl Default for FusionAhrsSettings {
    fn default() -> Self {
        Self {
            sample_rate: 100.0_f32,
            convention: FusionConvention::Nwu,
            gain: 0.5_f32,
            gyroscope_range: 0.0_f32,
            acceleration_rejection: 0.0_f32,
            magnetic_rejection: 0.0_f32,
            rejection_timeout: 0.0_f32,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FusionAhrsInternalStates {
    pub acceleration_error: f32,
    pub accelerometer_ignored: bool,
    pub acceleration_recovery_trigger: f32,
    pub magnetic_error: f32,
    pub magnetometer_ignored: bool,
    pub magnetic_recovery_trigger: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FusionAhrsFlags {
    pub startup: bool,
    pub overrange_recovery: bool,
    pub acceleration_recovery: bool,
    pub magnetic_recovery: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct FusionAhrs {
    pub sample_period: f32,
    pub convention: FusionConvention,
    pub gain: f32,
    pub startup_gain_rate: f32,
    pub overrange_enabled: bool,
    pub overrange_threshold: f32,
    pub acceleration_rejection: f32,
    pub magnetic_rejection: f32,
    pub rejection_timeout: i32,

    pub quaternion: FusionQuaternion,
    pub accelerometer: FusionVector,

    pub startup: bool,
    pub startup_gain: f32,

    pub overrange_recovery: bool,

    pub half_accelerometer_residual: FusionVector,
    pub acceleration_recovery_trigger: i32,
    pub acceleration_recovery_threshold: i32,
    pub accelerometer_ignored: bool,

    pub half_magnetometer_residual: FusionVector,
    pub magnetic_recovery_trigger: i32,
    pub magnetic_recovery_threshold: i32,
    pub magnetometer_ignored: bool,
}

impl Default for FusionAhrs {
    fn default() -> Self {
        Self::new()
    }
}

impl FusionAhrs {
    pub fn new() -> Self {
        let mut ahrs = Self {
            sample_period: 0.0,
            convention: FusionConvention::Nwu,
            gain: 0.0,
            startup_gain_rate: 0.0,
            overrange_enabled: false,
            overrange_threshold: 0.0,
            acceleration_rejection: f32::MAX,
            magnetic_rejection: f32::MAX,
            rejection_timeout: 0,
            quaternion: FUSION_QUATERNION_IDENTITY,
            accelerometer: FUSION_VECTOR_ZERO,
            startup: true,
            startup_gain: INITIAL_STARTUP_GAIN,
            overrange_recovery: false,
            half_accelerometer_residual: FUSION_VECTOR_ZERO,
            acceleration_recovery_trigger: 0,
            acceleration_recovery_threshold: 0,
            accelerometer_ignored: false,
            half_magnetometer_residual: FUSION_VECTOR_ZERO,
            magnetic_recovery_trigger: 0,
            magnetic_recovery_threshold: 0,
            magnetometer_ignored: false,
        };
        ahrs.set_settings(FusionAhrsSettings::default());
        ahrs.restart();
        ahrs
    }

    pub fn set_settings(&mut self, settings: FusionAhrsSettings) {
        self.sample_period = 1.0_f32 / settings.sample_rate;
        self.convention = settings.convention;

        self.gain = settings.gain;
        self.startup_gain_rate =
            ((INITIAL_STARTUP_GAIN - self.gain) / STARTUP_PERIOD) * self.sample_period;

        self.overrange_enabled = settings.gyroscope_range > 0.0_f32;
        self.overrange_threshold = 0.98_f32 * settings.gyroscope_range;

        self.acceleration_rejection = if settings.acceleration_rejection == 0.0_f32 {
            f32::MAX
        } else {
            let s = 0.5_f32 * fusion_degrees_to_radians(settings.acceleration_rejection).sin();
            s * s
        };
        self.magnetic_rejection = if settings.magnetic_rejection == 0.0_f32 {
            f32::MAX
        } else {
            let s = 0.5_f32 * fusion_degrees_to_radians(settings.magnetic_rejection).sin();
            s * s
        };
        self.rejection_timeout = (settings.sample_rate * settings.rejection_timeout) as i32;

        self.acceleration_recovery_threshold = self.rejection_timeout;
        self.magnetic_recovery_threshold = self.rejection_timeout;

        if (settings.gain == 0.0_f32) || (settings.rejection_timeout == 0.0_f32) {
            self.acceleration_rejection = f32::MAX;
            self.magnetic_rejection = f32::MAX;
        }
    }

    #[inline]
    pub fn set_sample_period(&mut self, sample_period: f32) {
        self.sample_period = sample_period;
    }

    pub fn restart(&mut self) {
        self.quaternion = FUSION_QUATERNION_IDENTITY;
        self.accelerometer = FUSION_VECTOR_ZERO;

        self.startup = true;
        self.startup_gain = INITIAL_STARTUP_GAIN;

        self.overrange_recovery = false;

        self.half_accelerometer_residual = FUSION_VECTOR_ZERO;
        self.acceleration_recovery_trigger = 0;
        self.acceleration_recovery_threshold = self.rejection_timeout;
        self.accelerometer_ignored = false;

        self.half_magnetometer_residual = FUSION_VECTOR_ZERO;
        self.magnetic_recovery_trigger = 0;
        self.magnetic_recovery_threshold = self.rejection_timeout;
        self.magnetometer_ignored = false;
    }

    pub fn skip_startup(&mut self) {
        self.startup = false;
        self.overrange_recovery = false;
    }

    #[inline]
    pub fn update(
        &mut self,
        gyroscope: FusionVector,
        accelerometer: FusionVector,
        magnetometer: FusionVector,
    ) {
        self.accelerometer = accelerometer;

        self.overrange(gyroscope);

        let gain = self.startup_step();

        let half_gyroscope = fusion_vector_scale(gyroscope, fusion_degrees_to_radians(0.5_f32));

        let half_gravity = self.half_gravity();

        let half_feedback = fusion_vector_add(
            self.half_inclination_feedback(half_gravity, accelerometer),
            self.half_heading_feedback(half_gravity, magnetometer),
        );

        let half_angular_rate =
            fusion_vector_add(half_gyroscope, fusion_vector_scale(half_feedback, gain));

        self.quaternion = fusion_quaternion_add(
            self.quaternion,
            fusion_quaternion_vector_product(
                self.quaternion,
                fusion_vector_scale(half_angular_rate, self.sample_period),
            ),
        );

        self.quaternion = fusion_quaternion_normalise(self.quaternion);
    }

    #[inline]
    fn overrange(&mut self, gyroscope: FusionVector) {
        if !self.overrange_enabled {
            return;
        }
        if (gyroscope.x.abs() <= self.overrange_threshold)
            && (gyroscope.y.abs() <= self.overrange_threshold)
            && (gyroscope.z.abs() <= self.overrange_threshold)
        {
            return;
        }
        self.soft_restart();
        self.overrange_recovery = true;
    }

    #[inline]
    fn soft_restart(&mut self) {
        let quaternion = self.quaternion;
        let accelerometer = self.accelerometer;
        self.restart();
        self.quaternion = quaternion;
        self.accelerometer = accelerometer;
    }

    #[inline]
    fn startup_step(&mut self) -> f32 {
        if !self.startup {
            return self.gain;
        }

        self.startup_gain -= self.startup_gain_rate;

        if self.startup_gain > self.gain {
            return self.startup_gain;
        }

        self.startup = false;
        self.overrange_recovery = false;

        self.gain
    }

    #[inline]
    fn half_inclination_feedback(
        &mut self,
        half_gravity: FusionVector,
        accelerometer: FusionVector,
    ) -> FusionVector {
        let mut half_inclination_feedback = FUSION_VECTOR_ZERO;
        self.accelerometer_ignored = true;
        if !fusion_vector_is_zero(accelerometer) {
            self.half_accelerometer_residual =
                residual(fusion_vector_normalise(accelerometer), half_gravity);

            if self.startup
                || (fusion_vector_norm_squared(self.half_accelerometer_residual)
                    <= self.acceleration_rejection)
            {
                self.accelerometer_ignored = false;
                self.acceleration_recovery_trigger -= 9;
            } else {
                self.acceleration_recovery_trigger += 1;
            }

            if self.acceleration_recovery_trigger > self.acceleration_recovery_threshold {
                self.acceleration_recovery_threshold = 0;
                self.accelerometer_ignored = false;
            } else {
                self.acceleration_recovery_threshold = self.rejection_timeout;
            }
            self.acceleration_recovery_trigger = clamp_i32(
                self.acceleration_recovery_trigger,
                0,
                self.rejection_timeout,
            );

            if !self.accelerometer_ignored {
                half_inclination_feedback = self.half_accelerometer_residual;
            }
        }
        half_inclination_feedback
    }

    #[inline]
    fn half_heading_feedback(
        &mut self,
        half_gravity: FusionVector,
        magnetometer: FusionVector,
    ) -> FusionVector {
        let mut half_heading_feedback = FUSION_VECTOR_ZERO;
        self.magnetometer_ignored = true;
        if !fusion_vector_is_zero(magnetometer) {
            let half_west = self.half_west();

            self.half_magnetometer_residual = residual(
                fusion_vector_normalise(fusion_vector_cross(half_gravity, magnetometer)),
                half_west,
            );

            if self.startup
                || (fusion_vector_norm_squared(self.half_magnetometer_residual)
                    <= self.magnetic_rejection)
            {
                self.magnetometer_ignored = false;
                self.magnetic_recovery_trigger -= 9;
            } else {
                self.magnetic_recovery_trigger += 1;
            }

            if self.magnetic_recovery_trigger > self.magnetic_recovery_threshold {
                self.magnetic_recovery_threshold = 0;
                self.magnetometer_ignored = false;
            } else {
                self.magnetic_recovery_threshold = self.rejection_timeout;
            }
            self.magnetic_recovery_trigger =
                clamp_i32(self.magnetic_recovery_trigger, 0, self.rejection_timeout);

            if !self.magnetometer_ignored {
                half_heading_feedback = self.half_magnetometer_residual;
            }
        }
        half_heading_feedback
    }

    #[inline]
    pub fn half_gravity(&self) -> FusionVector {
        let q = self.quaternion;
        match self.convention {
            FusionConvention::Nwu | FusionConvention::Enu => FusionVector {
                x: q.x * q.z - q.w * q.y,
                y: q.y * q.z + q.w * q.x,
                z: (q.w * q.w - 0.5_f32) + q.z * q.z,
            },
            FusionConvention::Ned => FusionVector {
                x: q.w * q.y - q.x * q.z,
                y: -1.0_f32 * (q.y * q.z + q.w * q.x),
                z: (0.5_f32 - q.w * q.w) - q.z * q.z,
            },
        }
    }

    #[inline]
    pub fn half_west(&self) -> FusionVector {
        let q = self.quaternion;
        match self.convention {
            FusionConvention::Nwu => FusionVector {
                x: q.x * q.y + q.w * q.z,
                y: (q.w * q.w - 0.5_f32) + q.y * q.y,
                z: q.y * q.z - q.w * q.x,
            },
            FusionConvention::Enu => FusionVector {
                x: (0.5_f32 - q.w * q.w) - q.x * q.x,
                y: q.w * q.z - q.x * q.y,
                z: -1.0_f32 * (q.x * q.z + q.w * q.y),
            },
            FusionConvention::Ned => FusionVector {
                x: -1.0_f32 * (q.x * q.y + q.w * q.z),
                y: (0.5_f32 - q.w * q.w) - q.y * q.y,
                z: q.w * q.x - q.y * q.z,
            },
        }
    }

    pub fn update_no_magnetometer(&mut self, gyroscope: FusionVector, accelerometer: FusionVector) {
        self.update(gyroscope, accelerometer, FUSION_VECTOR_ZERO);
        if self.startup {
            self.set_heading(0.0_f32);
        }
    }

    pub fn update_external_heading(
        &mut self,
        gyroscope: FusionVector,
        accelerometer: FusionVector,
        heading: f32,
    ) {
        let q = self.quaternion;
        let roll = (q.w * q.x + q.y * q.z).atan2((0.5_f32 - q.y * q.y) - q.x * q.x);
        let heading_radians = fusion_degrees_to_radians(heading);
        let sin_heading_radians = heading_radians.sin();
        let magnetometer = FusionVector {
            x: heading_radians.cos(),
            y: (-1.0_f32 * roll.cos()) * sin_heading_radians,
            z: sin_heading_radians * roll.sin(),
        };
        self.update(gyroscope, accelerometer, magnetometer);
    }

    #[inline]
    pub fn quaternion(&self) -> FusionQuaternion {
        self.quaternion
    }

    #[inline]
    pub fn set_quaternion(&mut self, quaternion: FusionQuaternion) {
        self.quaternion = quaternion;
    }

    #[inline]
    pub fn gravity(&self) -> FusionVector {
        fusion_vector_scale(self.half_gravity(), 2.0_f32)
    }

    #[inline]
    pub fn linear_acceleration(&self) -> FusionVector {
        fusion_vector_subtract(self.accelerometer, self.gravity())
    }

    #[inline]
    pub fn earth_acceleration(&self) -> FusionVector {
        let q = self.quaternion;
        let a = self.accelerometer;
        let mut acceleration = FusionVector {
            x: 2.0_f32
                * ((((q.w * q.w - 0.5_f32) + q.x * q.x) * a.x + (q.x * q.y - q.w * q.z) * a.y)
                    + (q.x * q.z + q.w * q.y) * a.z),
            y: 2.0_f32
                * (((q.x * q.y + q.w * q.z) * a.x + ((q.w * q.w - 0.5_f32) + q.y * q.y) * a.y)
                    + (q.y * q.z - q.w * q.x) * a.z),
            z: 2.0_f32
                * (((q.x * q.z - q.w * q.y) * a.x + (q.y * q.z + q.w * q.x) * a.y)
                    + ((q.w * q.w - 0.5_f32) + q.z * q.z) * a.z),
        };

        match self.convention {
            FusionConvention::Nwu | FusionConvention::Enu => {
                acceleration.z -= 1.0_f32;
            }
            FusionConvention::Ned => {
                acceleration.z += 1.0_f32;
            }
        }
        acceleration
    }

    #[inline]
    pub fn internal_states(&self) -> FusionAhrsInternalStates {
        FusionAhrsInternalStates {
            acceleration_error: fusion_radians_to_degrees(fusion_arc_sin(
                2.0_f32 * fusion_vector_norm(self.half_accelerometer_residual),
            )),
            accelerometer_ignored: self.accelerometer_ignored,
            acceleration_recovery_trigger: if self.rejection_timeout == 0 {
                0.0_f32
            } else {
                (self.acceleration_recovery_trigger as f32) / (self.rejection_timeout as f32)
            },
            magnetic_error: fusion_radians_to_degrees(fusion_arc_sin(
                2.0_f32 * fusion_vector_norm(self.half_magnetometer_residual),
            )),
            magnetometer_ignored: self.magnetometer_ignored,
            magnetic_recovery_trigger: if self.rejection_timeout == 0 {
                0.0_f32
            } else {
                (self.magnetic_recovery_trigger as f32) / (self.rejection_timeout as f32)
            },
        }
    }

    #[inline]
    pub fn flags(&self) -> FusionAhrsFlags {
        FusionAhrsFlags {
            startup: self.startup,
            overrange_recovery: self.overrange_recovery,
            acceleration_recovery: self.acceleration_recovery_trigger
                > self.acceleration_recovery_threshold,
            magnetic_recovery: self.magnetic_recovery_trigger > self.magnetic_recovery_threshold,
        }
    }

    pub fn set_heading(&mut self, heading: f32) {
        let q = self.quaternion;
        let yaw = (q.w * q.z + q.x * q.y).atan2((0.5_f32 - q.y * q.y) - q.z * q.z);
        let half_yaw_minus_heading = 0.5_f32 * (yaw - fusion_degrees_to_radians(heading));
        let rotation = FusionQuaternion {
            w: half_yaw_minus_heading.cos(),
            x: 0.0_f32,
            y: 0.0_f32,
            z: -1.0_f32 * half_yaw_minus_heading.sin(),
        };
        self.quaternion = fusion_quaternion_product(rotation, self.quaternion);
    }
}

#[inline]
fn residual(sensor: FusionVector, reference: FusionVector) -> FusionVector {
    if fusion_vector_dot(sensor, reference) > 0.0_f32 {
        return fusion_vector_cross(sensor, reference);
    }
    let cross = fusion_vector_cross(sensor, reference);
    if fusion_vector_is_zero(cross) {
        return FUSION_VECTOR_ZERO;
    }
    fusion_vector_normalise(cross)
}

#[inline]
fn clamp_i32(value: i32, min: i32, max: i32) -> i32 {
    if value < min {
        return min;
    }
    if value > max {
        return max;
    }
    value
}
