//! Coarse-grained block pipeline exposing narrow slice/array boundaries for `FusionBias` + `FusionAhrs`.
//!
//! Includes Stage 5 Bucket A pure-Rust backports:
//! - Register-budgeted state hoisting across block loops with L1d-resident settings
//! - Hoisted NWU convention specialization
//! - Cold-outlined `dot <= 0.0` residual slow path
//! - Quaternion-product CSE across `half_gravity`/`half_west` and `linear_accel`/`earth_accel`
//! - Runtime-dispatched AVX2 8-wide SoA `process_bank8_core` (with 0-ULP scalar fallback)

use crate::ahrs::{FusionAhrs, FusionAhrsSettings};
use crate::bias::{FusionBias, FusionBiasSettings};
use crate::compass::fusion_compass;
use crate::convention::FusionConvention;
use crate::math::{
    FusionQuaternion, FusionVector, fusion_arc_sin, fusion_fast_inverse_sqrt,
    fusion_quaternion_to_euler, fusion_radians_to_degrees,
};

const INITIAL_STARTUP_GAIN: f32 = 10.0_f32;
const HALF_DEG_TO_RAD: f32 = f32::from_bits(0x3c0e_fa35_u32);

/// Default oracle settings matching `oracle/manifest.json` and `gen_oracle.c`.
pub fn oracle_default_settings() -> (FusionAhrsSettings, FusionBiasSettings) {
    let ahrs = FusionAhrsSettings {
        sample_rate: 100.0_f32,
        convention: FusionConvention::Nwu,
        gain: 0.5_f32,
        gyroscope_range: 2000.0_f32,
        acceleration_rejection: 10.0_f32,
        magnetic_rejection: 10.0_f32,
        rejection_timeout: 5.0_f32,
    };
    let bias = FusionBiasSettings {
        sample_rate: 100.0_f32,
        stationary_threshold: 3.0_f32,
        stationary_period: 3.0_f32,
    };
    (ahrs, bias)
}

#[inline(always)]
fn vec_norm_fast(x: f32, y: f32, z: f32) -> (f32, f32, f32) {
    let inv = fusion_fast_inverse_sqrt((x * x + y * y) + z * z);
    (x * inv, y * inv, z * inv)
}

#[cold]
#[inline(never)]
fn residual_ge90_cold(cx: f32, cy: f32, cz: f32) -> (f32, f32, f32) {
    if (cx == 0.0_f32) && (cy == 0.0_f32) && (cz == 0.0_f32) {
        (0.0_f32, 0.0_f32, 0.0_f32)
    } else {
        vec_norm_fast(cx, cy, cz)
    }
}

#[inline(always)]
fn residual_fast(sx: f32, sy: f32, sz: f32, rx: f32, ry: f32, rz: f32) -> (f32, f32, f32) {
    let dot = (sx * rx + sy * ry) + sz * rz;
    let cx = sy * rz - sz * ry;
    let cy = sz * rx - sx * rz;
    let cz = sx * ry - sy * rx;
    if dot > 0.0_f32 {
        (cx, cy, cz)
    } else {
        residual_ge90_cold(cx, cy, cz)
    }
}

#[inline(always)]
fn clamp_i32_fast(v: i32, lo: i32, hi: i32) -> i32 {
    v.clamp(lo, hi)
}

/// Complete single-IMU pipeline (bias + AHRS + derived outputs).
#[derive(Clone, Copy, Debug)]
pub struct FusionPipeline {
    pub bias: FusionBias,
    pub ahrs: FusionAhrs,
}

impl Default for FusionPipeline {
    fn default() -> Self {
        Self::new_oracle_default()
    }
}

impl FusionPipeline {
    pub fn new(ahrs_settings: FusionAhrsSettings, bias_settings: FusionBiasSettings) -> Self {
        let mut ahrs = FusionAhrs::new();
        ahrs.set_settings(ahrs_settings);
        let mut bias = FusionBias::new();
        bias.set_settings(bias_settings);
        Self { bias, ahrs }
    }

    pub fn new_oracle_default() -> Self {
        let (a, b) = oracle_default_settings();
        Self::new(a, b)
    }

    /// Process a block of IMU samples (`[dt, gx, gy, gz, ax, ay, az, mx, my, mz]`)
    /// into full 27-float telemetry rows matching `oracle/manifest.json`.
    pub fn process_block(&mut self, inputs: &[[f32; 10]], out: &mut [[f32; 27]]) {
        #[cfg(feature = "rattle")]
        {
            use crate::rattle::KernelSelector;
            match KernelSelector::active() {
                KernelSelector::Rust => {}
                KernelSelector::Quat => {
                    self.process_block_with_rattle_quat(inputs, out);
                    return;
                }
                KernelSelector::Ahrs | KernelSelector::All => {
                    crate::rattle::process_telemetry_block_base(
                        &mut self.bias,
                        &mut self.ahrs,
                        inputs,
                        out,
                    );
                    return;
                }
                KernelSelector::Opt => {
                    crate::rattle::process_telemetry_block_opt(
                        &mut self.bias,
                        &mut self.ahrs,
                        inputs,
                        out,
                    );
                    return;
                }
            }
        }
        self.process_block_rust_opt(inputs, out);
    }

    #[cfg(feature = "rattle")]
    fn process_block_with_rattle_quat(&mut self, inputs: &[[f32; 10]], out: &mut [[f32; 27]]) {
        let n = inputs.len().min(out.len());
        let mut qs = vec![[0.0_f32; 4]; n];
        let mut accels = vec![[0.0_f32; 3]; n];
        let mut lin_out = vec![[0.0_f32; 3]; n];
        let mut earth_out = vec![[0.0_f32; 3]; n];
        for i in 0..n {
            let row = inputs[i];
            let dt = row[0];
            let gyro = FusionVector::new(row[1], row[2], row[3]);
            let accel = FusionVector::new(row[4], row[5], row[6]);
            let mag = FusionVector::new(row[7], row[8], row[9]);

            let gyro_corr = self.bias.update(gyro);
            self.ahrs.set_sample_period(dt);
            self.ahrs.update(gyro_corr, accel, mag);

            let q = self.ahrs.quaternion();
            qs[i] = q.to_array();
            accels[i] = accel.to_array();

            let euler = fusion_quaternion_to_euler(q);
            let heading = fusion_compass(accel, mag, self.ahrs.convention);
            let is = self.ahrs.internal_states();
            let fl = self.ahrs.flags();

            out[i] = [
                gyro_corr.x,
                gyro_corr.y,
                gyro_corr.z,
                q.w,
                q.x,
                q.y,
                q.z,
                euler.roll,
                euler.pitch,
                euler.yaw,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                heading,
                is.acceleration_error,
                if is.accelerometer_ignored { 1.0 } else { 0.0 },
                is.acceleration_recovery_trigger,
                is.magnetic_error,
                if is.magnetometer_ignored { 1.0 } else { 0.0 },
                is.magnetic_recovery_trigger,
                if fl.startup { 1.0 } else { 0.0 },
                if fl.overrange_recovery { 1.0 } else { 0.0 },
                if fl.acceleration_recovery { 1.0 } else { 0.0 },
                if fl.magnetic_recovery { 1.0 } else { 0.0 },
            ];
        }
        crate::rattle::project_accel_block(
            &qs,
            &accels,
            self.ahrs.convention.as_u32(),
            &mut lin_out,
            &mut earth_out,
        );
        for i in 0..n {
            out[i][10] = lin_out[i][0];
            out[i][11] = lin_out[i][1];
            out[i][12] = lin_out[i][2];
            out[i][13] = earth_out[i][0];
            out[i][14] = earth_out[i][1];
            out[i][15] = earth_out[i][2];
        }
    }

    fn process_block_rust_generic(&mut self, inputs: &[[f32; 10]], out: &mut [[f32; 27]]) {
        let n = inputs.len().min(out.len());
        for (row, dst) in inputs[..n].iter().zip(out[..n].iter_mut()) {
            let dt = row[0];
            let gyro = FusionVector::new(row[1], row[2], row[3]);
            let accel = FusionVector::new(row[4], row[5], row[6]);
            let mag = FusionVector::new(row[7], row[8], row[9]);

            let gyro_corr = self.bias.update(gyro);
            self.ahrs.set_sample_period(dt);
            self.ahrs.update(gyro_corr, accel, mag);

            let q = self.ahrs.quaternion();
            let euler = fusion_quaternion_to_euler(q);
            let linear = self.ahrs.linear_acceleration();
            let earth = self.ahrs.earth_acceleration();
            let heading = fusion_compass(accel, mag, self.ahrs.convention);
            let is = self.ahrs.internal_states();
            let fl = self.ahrs.flags();

            *dst = [
                gyro_corr.x,
                gyro_corr.y,
                gyro_corr.z,
                q.w,
                q.x,
                q.y,
                q.z,
                euler.roll,
                euler.pitch,
                euler.yaw,
                linear.x,
                linear.y,
                linear.z,
                earth.x,
                earth.y,
                earth.z,
                heading,
                is.acceleration_error,
                if is.accelerometer_ignored { 1.0 } else { 0.0 },
                is.acceleration_recovery_trigger,
                is.magnetic_error,
                if is.magnetometer_ignored { 1.0 } else { 0.0 },
                is.magnetic_recovery_trigger,
                if fl.startup { 1.0 } else { 0.0 },
                if fl.overrange_recovery { 1.0 } else { 0.0 },
                if fl.acceleration_recovery { 1.0 } else { 0.0 },
                if fl.magnetic_recovery { 1.0 } else { 0.0 },
            ];
        }
    }

    /// Stage 5 Bucket A backport: register-hoisted, NWU-specialized, CSE-fused single-pass telemetry.
    fn process_block_rust_opt(&mut self, inputs: &[[f32; 10]], out: &mut [[f32; 27]]) {
        if self.ahrs.convention != FusionConvention::Nwu {
            self.process_block_rust_generic(inputs, out);
            return;
        }
        let n = inputs.len().min(out.len());
        if n == 0 {
            return;
        }

        let b_thresh = self.bias.settings.stationary_threshold;
        let b_coeff = self.bias.filter_coefficient;
        let b_timeout = self.bias.timeout;
        let mut b_ox = self.bias.offset.x;
        let mut b_oy = self.bias.offset.y;
        let mut b_oz = self.bias.offset.z;
        let mut b_timer = self.bias.timer;

        let a_gain = self.ahrs.gain;
        let a_sgr = self.ahrs.startup_gain_rate;
        let ov_en = self.ahrs.overrange_enabled;
        let a_ov_thr = self.ahrs.overrange_threshold;
        let a_acc_rej = self.ahrs.acceleration_rejection;
        let a_mag_rej = self.ahrs.magnetic_rejection;
        let timeout = self.ahrs.rejection_timeout;
        let timeout_f = timeout as f32;

        let mut qw = self.ahrs.quaternion.w;
        let mut qx = self.ahrs.quaternion.x;
        let mut qy = self.ahrs.quaternion.y;
        let mut qz = self.ahrs.quaternion.z;
        let mut s_gain = self.ahrs.startup_gain;
        let mut startup = self.ahrs.startup;
        let mut ov_rec = self.ahrs.overrange_recovery;
        let mut har = self.ahrs.half_accelerometer_residual;
        let mut acc_trig = self.ahrs.acceleration_recovery_trigger;
        let mut acc_thresh = self.ahrs.acceleration_recovery_threshold;
        let mut acc_ign = self.ahrs.accelerometer_ignored;
        let mut hmr = self.ahrs.half_magnetometer_residual;
        let mut mag_trig = self.ahrs.magnetic_recovery_trigger;
        let mut mag_thresh = self.ahrs.magnetic_recovery_threshold;
        let mut mag_ign = self.ahrs.magnetometer_ignored;

        for (row, dst) in inputs[..n].iter().zip(out[..n].iter_mut()) {
            let dt = row[0];
            let gcx = row[1] - b_ox;
            let gcy = row[2] - b_oy;
            let gcz = row[3] - b_oz;
            if (gcx.abs() > b_thresh) || (gcy.abs() > b_thresh) || (gcz.abs() > b_thresh) {
                b_timer = 0;
            } else if b_timer < b_timeout {
                b_timer += 1;
            } else {
                b_ox += gcx * b_coeff;
                b_oy += gcy * b_coeff;
                b_oz += gcz * b_coeff;
            }

            let ax = row[4];
            let ay = row[5];
            let az = row[6];
            let mx = row[7];
            let my = row[8];
            let mz = row[9];

            if ov_en
                && !((gcx.abs() <= a_ov_thr) && (gcy.abs() <= a_ov_thr) && (gcz.abs() <= a_ov_thr))
            {
                startup = true;
                s_gain = INITIAL_STARTUP_GAIN;
                ov_rec = true;
                har = FusionVector::new(0.0, 0.0, 0.0);
                acc_trig = 0;
                acc_thresh = timeout;
                hmr = FusionVector::new(0.0, 0.0, 0.0);
                mag_trig = 0;
                mag_thresh = timeout;
            }

            let gain_eff = if !startup {
                a_gain
            } else {
                s_gain -= a_sgr;
                if s_gain > a_gain {
                    s_gain
                } else {
                    startup = false;
                    ov_rec = false;
                    a_gain
                }
            };

            let qw2_mh = qw * qw - 0.5_f32;
            let qy_qz = qy * qz;
            let qw_qx = qw * qx;
            let hg_x = qx * qz - qw * qy;
            let hg_y = qy_qz + qw_qx;
            let hg_z = qw2_mh + qz * qz;

            let (hi_x, hi_y, hi_z, acc_res_nsq) = if (ax == 0.0) && (ay == 0.0) && (az == 0.0) {
                acc_ign = true;
                (
                    0.0_f32,
                    0.0_f32,
                    0.0_f32,
                    (har.x * har.x + har.y * har.y) + har.z * har.z,
                )
            } else {
                let (anx, any, anz) = vec_norm_fast(ax, ay, az);
                let (rx, ry, rz) = residual_fast(anx, any, anz, hg_x, hg_y, hg_z);
                har = FusionVector::new(rx, ry, rz);
                let r_nsq = (rx * rx + ry * ry) + rz * rz;
                if startup || (r_nsq <= a_acc_rej) {
                    acc_ign = false;
                    acc_trig -= 9;
                } else {
                    acc_ign = true;
                    acc_trig += 1;
                }
                if acc_trig > acc_thresh {
                    acc_thresh = 0;
                    acc_ign = false;
                } else {
                    acc_thresh = timeout;
                }
                acc_trig = clamp_i32_fast(acc_trig, 0, timeout);
                if !acc_ign {
                    (rx, ry, rz, r_nsq)
                } else {
                    (0.0_f32, 0.0_f32, 0.0_f32, r_nsq)
                }
            };

            let (hh_x, hh_y, hh_z, mag_res_nsq) = if (mx == 0.0) && (my == 0.0) && (mz == 0.0) {
                mag_ign = true;
                (
                    0.0_f32,
                    0.0_f32,
                    0.0_f32,
                    (hmr.x * hmr.x + hmr.y * hmr.y) + hmr.z * hmr.z,
                )
            } else {
                let hw_x = qx * qy + qw * qz;
                let hw_y = qw2_mh + qy * qy;
                let hw_z = qy_qz - qw_qx;
                let cx = hg_y * mz - hg_z * my;
                let cy = hg_z * mx - hg_x * mz;
                let cz = hg_x * my - hg_y * mx;
                let (mnx, mny, mnz) = vec_norm_fast(cx, cy, cz);
                let (rx, ry, rz) = residual_fast(mnx, mny, mnz, hw_x, hw_y, hw_z);
                hmr = FusionVector::new(rx, ry, rz);
                let r_nsq = (rx * rx + ry * ry) + rz * rz;
                if startup || (r_nsq <= a_mag_rej) {
                    mag_ign = false;
                    mag_trig -= 9;
                } else {
                    mag_ign = true;
                    mag_trig += 1;
                }
                if mag_trig > mag_thresh {
                    mag_thresh = 0;
                    mag_ign = false;
                } else {
                    mag_thresh = timeout;
                }
                mag_trig = clamp_i32_fast(mag_trig, 0, timeout);
                if !mag_ign {
                    (rx, ry, rz, r_nsq)
                } else {
                    (0.0_f32, 0.0_f32, 0.0_f32, r_nsq)
                }
            };

            let vx = (gcx * HALF_DEG_TO_RAD + (hi_x + hh_x) * gain_eff) * dt;
            let vy = (gcy * HALF_DEG_TO_RAD + (hi_y + hh_y) * gain_eff) * dt;
            let vz = (gcz * HALF_DEG_TO_RAD + (hi_z + hh_z) * gain_eff) * dt;

            let qw_u = qw + (((-qx) * vx - qy * vy) - qz * vz);
            let qx_u = qx + ((qw * vx + qy * vz) - qz * vy);
            let qy_u = qy + ((qw * vy - qx * vz) + qz * vx);
            let qz_u = qz + ((qw * vz + qx * vy) - qy * vx);

            let inv_q =
                fusion_fast_inverse_sqrt(((qw_u * qw_u + qx_u * qx_u) + qy_u * qy_u) + qz_u * qz_u);
            qw = qw_u * inv_q;
            qx = qx_u * inv_q;
            qy = qy_u * inv_q;
            qz = qz_u * inv_q;

            // Fused linear + earth acceleration + Euler reusing q_next products!
            let n_qw2_mh = qw * qw - 0.5_f32;
            let n_qx_qy = qx * qy;
            let n_qw_qz = qw * qz;
            let n_qx_qz = qx * qz;
            let n_qw_qy = qw * qy;
            let n_qy_qz = qy * qz;
            let n_qw_qx = qw * qx;

            let r31 = n_qx_qz - n_qw_qy;
            let r32 = n_qy_qz + n_qw_qx;
            let r33 = n_qw2_mh + qz * qz;

            let lin_x = ax - r31 * 2.0_f32;
            let lin_y = ay - r32 * 2.0_f32;
            let lin_z = az - r33 * 2.0_f32;

            let earth_x = 2.0_f32
                * ((((n_qw2_mh + qx * qx) * ax) + (n_qx_qy - n_qw_qz) * ay)
                    + (n_qx_qz + n_qw_qy) * az);
            let earth_y = 2.0_f32
                * (((n_qx_qy + n_qw_qz) * ax + (n_qw2_mh + qy * qy) * ay)
                    + (n_qy_qz - n_qw_qx) * az);
            let earth_z = 2.0_f32 * ((r31 * ax + r32 * ay) + r33 * az) - 1.0_f32;

            let euler = fusion_quaternion_to_euler(FusionQuaternion::new(qw, qx, qy, qz));
            let heading = fusion_compass(
                FusionVector::new(ax, ay, az),
                FusionVector::new(mx, my, mz),
                FusionConvention::Nwu,
            );
            let acc_err = fusion_radians_to_degrees(fusion_arc_sin(2.0_f32 * acc_res_nsq.sqrt()));
            let mag_err = fusion_radians_to_degrees(fusion_arc_sin(2.0_f32 * mag_res_nsq.sqrt()));
            let acc_trig_ratio = if timeout == 0 {
                0.0_f32
            } else {
                (acc_trig as f32) / timeout_f
            };
            let mag_trig_ratio = if timeout == 0 {
                0.0_f32
            } else {
                (mag_trig as f32) / timeout_f
            };

            *dst = [
                gcx,
                gcy,
                gcz,
                qw,
                qx,
                qy,
                qz,
                euler.roll,
                euler.pitch,
                euler.yaw,
                lin_x,
                lin_y,
                lin_z,
                earth_x,
                earth_y,
                earth_z,
                heading,
                acc_err,
                if acc_ign { 1.0 } else { 0.0 },
                acc_trig_ratio,
                mag_err,
                if mag_ign { 1.0 } else { 0.0 },
                mag_trig_ratio,
                if startup { 1.0 } else { 0.0 },
                if ov_rec { 1.0 } else { 0.0 },
                if acc_trig > acc_thresh { 1.0 } else { 0.0 },
                if mag_trig > mag_thresh { 1.0 } else { 0.0 },
            ];
        }

        let last = inputs[n - 1];
        self.bias.offset = FusionVector::new(b_ox, b_oy, b_oz);
        self.bias.timer = b_timer;
        self.ahrs.sample_period = last[0];
        self.ahrs.quaternion = FusionQuaternion::new(qw, qx, qy, qz);
        self.ahrs.accelerometer = FusionVector::new(last[4], last[5], last[6]);
        self.ahrs.startup_gain = s_gain;
        self.ahrs.startup = startup;
        self.ahrs.overrange_recovery = ov_rec;
        self.ahrs.half_accelerometer_residual = har;
        self.ahrs.acceleration_recovery_trigger = acc_trig;
        self.ahrs.acceleration_recovery_threshold = acc_thresh;
        self.ahrs.accelerometer_ignored = acc_ign;
        self.ahrs.half_magnetometer_residual = hmr;
        self.ahrs.magnetic_recovery_trigger = mag_trig;
        self.ahrs.magnetic_recovery_threshold = mag_thresh;
        self.ahrs.magnetometer_ignored = mag_ign;
    }

    /// Hot-path AHRS+Bias+Linear/Earth acceleration block step (pure algebraic, 0 transcendentals).
    /// Outputs `[gx_corr, gy_corr, gz_corr, qw, qx, qy, qz, lin_x, lin_y, lin_z, earth_x, earth_y, earth_z]`
    /// per frame.
    pub fn process_core_block(&mut self, inputs: &[[f32; 10]], out: &mut [[f32; 13]]) {
        #[cfg(feature = "rattle")]
        {
            use crate::rattle::KernelSelector;
            match KernelSelector::active() {
                KernelSelector::Rust => {}
                KernelSelector::Quat => {
                    let n = inputs.len().min(out.len());
                    let mut qs = vec![[0.0_f32; 4]; n];
                    let mut accels = vec![[0.0_f32; 3]; n];
                    let mut lin_out = vec![[0.0_f32; 3]; n];
                    let mut earth_out = vec![[0.0_f32; 3]; n];
                    for i in 0..n {
                        let row = inputs[i];
                        let gyro = FusionVector::new(row[1], row[2], row[3]);
                        let accel = FusionVector::new(row[4], row[5], row[6]);
                        let mag = FusionVector::new(row[7], row[8], row[9]);
                        let gyro_corr = self.bias.update(gyro);
                        self.ahrs.set_sample_period(row[0]);
                        self.ahrs.update(gyro_corr, accel, mag);
                        let q = self.ahrs.quaternion();
                        qs[i] = q.to_array();
                        accels[i] = accel.to_array();
                        out[i][0] = gyro_corr.x;
                        out[i][1] = gyro_corr.y;
                        out[i][2] = gyro_corr.z;
                        out[i][3] = q.w;
                        out[i][4] = q.x;
                        out[i][5] = q.y;
                        out[i][6] = q.z;
                    }
                    crate::rattle::project_accel_block(
                        &qs,
                        &accels,
                        self.ahrs.convention.as_u32(),
                        &mut lin_out,
                        &mut earth_out,
                    );
                    for i in 0..n {
                        out[i][7] = lin_out[i][0];
                        out[i][8] = lin_out[i][1];
                        out[i][9] = lin_out[i][2];
                        out[i][10] = earth_out[i][0];
                        out[i][11] = earth_out[i][1];
                        out[i][12] = earth_out[i][2];
                    }
                    return;
                }
                KernelSelector::Ahrs | KernelSelector::All => {
                    crate::rattle::process_core_block_base(
                        &mut self.bias,
                        &mut self.ahrs,
                        inputs,
                        out,
                    );
                    return;
                }
                KernelSelector::Opt => {
                    crate::rattle::process_core_block_opt(
                        &mut self.bias,
                        &mut self.ahrs,
                        inputs,
                        out,
                    );
                    return;
                }
            }
        }
        self.process_core_block_rust_opt(inputs, out);
    }

    fn process_core_block_rust_generic(&mut self, inputs: &[[f32; 10]], out: &mut [[f32; 13]]) {
        let n = inputs.len().min(out.len());
        for (row, dst) in inputs[..n].iter().zip(out[..n].iter_mut()) {
            let dt = row[0];
            let gyro = FusionVector::new(row[1], row[2], row[3]);
            let accel = FusionVector::new(row[4], row[5], row[6]);
            let mag = FusionVector::new(row[7], row[8], row[9]);

            let gyro_corr = self.bias.update(gyro);
            self.ahrs.set_sample_period(dt);
            self.ahrs.update(gyro_corr, accel, mag);

            let q = self.ahrs.quaternion();
            let linear = self.ahrs.linear_acceleration();
            let earth = self.ahrs.earth_acceleration();

            *dst = [
                gyro_corr.x,
                gyro_corr.y,
                gyro_corr.z,
                q.w,
                q.x,
                q.y,
                q.z,
                linear.x,
                linear.y,
                linear.z,
                earth.x,
                earth.y,
                earth.z,
            ];
        }
    }

    /// Stage 5 Bucket A backport: register-budgeted, NWU-specialized, CSE-fused core block.
    fn process_core_block_rust_opt(&mut self, inputs: &[[f32; 10]], out: &mut [[f32; 13]]) {
        if self.ahrs.convention != FusionConvention::Nwu {
            self.process_core_block_rust_generic(inputs, out);
            return;
        }
        let n = inputs.len().min(out.len());
        if n == 0 {
            return;
        }

        let b_thresh = self.bias.settings.stationary_threshold;
        let b_coeff = self.bias.filter_coefficient;
        let b_timeout = self.bias.timeout;
        let mut b_ox = self.bias.offset.x;
        let mut b_oy = self.bias.offset.y;
        let mut b_oz = self.bias.offset.z;
        let mut b_timer = self.bias.timer;

        let a_gain = self.ahrs.gain;
        let a_sgr = self.ahrs.startup_gain_rate;
        let ov_en = self.ahrs.overrange_enabled;
        let a_ov_thr = self.ahrs.overrange_threshold;
        let a_acc_rej = self.ahrs.acceleration_rejection;
        let a_mag_rej = self.ahrs.magnetic_rejection;
        let timeout = self.ahrs.rejection_timeout;

        let mut qw = self.ahrs.quaternion.w;
        let mut qx = self.ahrs.quaternion.x;
        let mut qy = self.ahrs.quaternion.y;
        let mut qz = self.ahrs.quaternion.z;
        let mut s_gain = self.ahrs.startup_gain;
        let mut startup = self.ahrs.startup;
        let mut ov_rec = self.ahrs.overrange_recovery;
        let mut acc_trig = self.ahrs.acceleration_recovery_trigger;
        let mut acc_thresh = self.ahrs.acceleration_recovery_threshold;
        let mut acc_ign = self.ahrs.accelerometer_ignored;
        let mut mag_trig = self.ahrs.magnetic_recovery_trigger;
        let mut mag_thresh = self.ahrs.magnetic_recovery_threshold;
        let mut mag_ign = self.ahrs.magnetometer_ignored;

        for (row, dst) in inputs[..n].iter().zip(out[..n].iter_mut()) {
            let dt = row[0];
            let gcx = row[1] - b_ox;
            let gcy = row[2] - b_oy;
            let gcz = row[3] - b_oz;
            if (gcx.abs() > b_thresh) || (gcy.abs() > b_thresh) || (gcz.abs() > b_thresh) {
                b_timer = 0;
            } else if b_timer < b_timeout {
                b_timer += 1;
            } else {
                b_ox += gcx * b_coeff;
                b_oy += gcy * b_coeff;
                b_oz += gcz * b_coeff;
            }

            let ax = row[4];
            let ay = row[5];
            let az = row[6];
            let mx = row[7];
            let my = row[8];
            let mz = row[9];

            if ov_en
                && !((gcx.abs() <= a_ov_thr) && (gcy.abs() <= a_ov_thr) && (gcz.abs() <= a_ov_thr))
            {
                startup = true;
                s_gain = INITIAL_STARTUP_GAIN;
                ov_rec = true;
                self.ahrs.half_accelerometer_residual = FusionVector::new(0.0, 0.0, 0.0);
                acc_trig = 0;
                acc_thresh = timeout;
                self.ahrs.half_magnetometer_residual = FusionVector::new(0.0, 0.0, 0.0);
                mag_trig = 0;
                mag_thresh = timeout;
            }

            let gain_eff = if !startup {
                a_gain
            } else {
                s_gain -= a_sgr;
                if s_gain > a_gain {
                    s_gain
                } else {
                    startup = false;
                    ov_rec = false;
                    a_gain
                }
            };

            let qw2_mh = qw * qw - 0.5_f32;
            let qy_qz = qy * qz;
            let qw_qx = qw * qx;
            let hg_x = qx * qz - qw * qy;
            let hg_y = qy_qz + qw_qx;
            let hg_z = qw2_mh + qz * qz;

            let (hi_x, hi_y, hi_z) = if (ax == 0.0) && (ay == 0.0) && (az == 0.0) {
                acc_ign = true;
                (0.0_f32, 0.0_f32, 0.0_f32)
            } else {
                let (anx, any, anz) = vec_norm_fast(ax, ay, az);
                let (rx, ry, rz) = residual_fast(anx, any, anz, hg_x, hg_y, hg_z);
                self.ahrs.half_accelerometer_residual = FusionVector::new(rx, ry, rz);
                let r_nsq = (rx * rx + ry * ry) + rz * rz;
                if startup || (r_nsq <= a_acc_rej) {
                    acc_ign = false;
                    acc_trig -= 9;
                } else {
                    acc_ign = true;
                    acc_trig += 1;
                }
                if acc_trig > acc_thresh {
                    acc_thresh = 0;
                    acc_ign = false;
                } else {
                    acc_thresh = timeout;
                }
                acc_trig = clamp_i32_fast(acc_trig, 0, timeout);
                if !acc_ign {
                    (rx, ry, rz)
                } else {
                    (0.0_f32, 0.0_f32, 0.0_f32)
                }
            };

            let (hh_x, hh_y, hh_z) = if (mx == 0.0) && (my == 0.0) && (mz == 0.0) {
                mag_ign = true;
                (0.0_f32, 0.0_f32, 0.0_f32)
            } else {
                let hw_x = qx * qy + qw * qz;
                let hw_y = qw2_mh + qy * qy;
                let hw_z = qy_qz - qw_qx;
                let cx = hg_y * mz - hg_z * my;
                let cy = hg_z * mx - hg_x * mz;
                let cz = hg_x * my - hg_y * mx;
                let (mnx, mny, mnz) = vec_norm_fast(cx, cy, cz);
                let (rx, ry, rz) = residual_fast(mnx, mny, mnz, hw_x, hw_y, hw_z);
                self.ahrs.half_magnetometer_residual = FusionVector::new(rx, ry, rz);
                let r_nsq = (rx * rx + ry * ry) + rz * rz;
                if startup || (r_nsq <= a_mag_rej) {
                    mag_ign = false;
                    mag_trig -= 9;
                } else {
                    mag_ign = true;
                    mag_trig += 1;
                }
                if mag_trig > mag_thresh {
                    mag_thresh = 0;
                    mag_ign = false;
                } else {
                    mag_thresh = timeout;
                }
                mag_trig = clamp_i32_fast(mag_trig, 0, timeout);
                if !mag_ign {
                    (rx, ry, rz)
                } else {
                    (0.0_f32, 0.0_f32, 0.0_f32)
                }
            };

            let vx = (gcx * HALF_DEG_TO_RAD + (hi_x + hh_x) * gain_eff) * dt;
            let vy = (gcy * HALF_DEG_TO_RAD + (hi_y + hh_y) * gain_eff) * dt;
            let vz = (gcz * HALF_DEG_TO_RAD + (hi_z + hh_z) * gain_eff) * dt;

            let qw_u = qw + (((-qx) * vx - qy * vy) - qz * vz);
            let qx_u = qx + ((qw * vx + qy * vz) - qz * vy);
            let qy_u = qy + ((qw * vy - qx * vz) + qz * vx);
            let qz_u = qz + ((qw * vz + qx * vy) - qy * vx);

            let inv_q =
                fusion_fast_inverse_sqrt(((qw_u * qw_u + qx_u * qx_u) + qy_u * qy_u) + qz_u * qz_u);
            qw = qw_u * inv_q;
            qx = qx_u * inv_q;
            qy = qy_u * inv_q;
            qz = qz_u * inv_q;

            let n_qw2_mh = qw * qw - 0.5_f32;
            let n_qx_qy = qx * qy;
            let n_qw_qz = qw * qz;
            let n_qx_qz = qx * qz;
            let n_qw_qy = qw * qy;
            let n_qy_qz = qy * qz;
            let n_qw_qx = qw * qx;

            let r31 = n_qx_qz - n_qw_qy;
            let r32 = n_qy_qz + n_qw_qx;
            let r33 = n_qw2_mh + qz * qz;

            let lin_x = ax - r31 * 2.0_f32;
            let lin_y = ay - r32 * 2.0_f32;
            let lin_z = az - r33 * 2.0_f32;

            let earth_x = 2.0_f32
                * ((((n_qw2_mh + qx * qx) * ax) + (n_qx_qy - n_qw_qz) * ay)
                    + (n_qx_qz + n_qw_qy) * az);
            let earth_y = 2.0_f32
                * (((n_qx_qy + n_qw_qz) * ax + (n_qw2_mh + qy * qy) * ay)
                    + (n_qy_qz - n_qw_qx) * az);
            let earth_z = 2.0_f32 * ((r31 * ax + r32 * ay) + r33 * az) - 1.0_f32;

            *dst = [
                gcx, gcy, gcz, qw, qx, qy, qz, lin_x, lin_y, lin_z, earth_x, earth_y, earth_z,
            ];
        }

        let last = inputs[n - 1];
        self.bias.offset = FusionVector::new(b_ox, b_oy, b_oz);
        self.bias.timer = b_timer;
        self.ahrs.sample_period = last[0];
        self.ahrs.quaternion = FusionQuaternion::new(qw, qx, qy, qz);
        self.ahrs.accelerometer = FusionVector::new(last[4], last[5], last[6]);
        self.ahrs.startup_gain = s_gain;
        self.ahrs.startup = startup;
        self.ahrs.overrange_recovery = ov_rec;
        self.ahrs.acceleration_recovery_trigger = acc_trig;
        self.ahrs.acceleration_recovery_threshold = acc_thresh;
        self.ahrs.accelerometer_ignored = acc_ign;
        self.ahrs.magnetic_recovery_trigger = mag_trig;
        self.ahrs.magnetic_recovery_threshold = mag_thresh;
        self.ahrs.magnetometer_ignored = mag_ign;
    }
}

/// 8-channel multi-IMU bank (e.g., quadruped/humanoid robot with 8 simultaneous IMUs).
#[derive(Clone, Copy, Debug)]
pub struct FusionPipelineBank8 {
    pub channels: [FusionPipeline; 8],
}

impl Default for FusionPipelineBank8 {
    fn default() -> Self {
        Self::new_oracle_default()
    }
}

impl FusionPipelineBank8 {
    pub fn new_oracle_default() -> Self {
        Self {
            channels: [FusionPipeline::new_oracle_default(); 8],
        }
    }

    /// Process `frames` time steps across 8 independent IMU streams.
    #[allow(clippy::too_many_arguments)]
    pub fn process_bank8_core(
        &mut self,
        dt: &[[f32; 8]],
        gx: &[[f32; 8]],
        gy: &[[f32; 8]],
        gz: &[[f32; 8]],
        ax: &[[f32; 8]],
        ay: &[[f32; 8]],
        az: &[[f32; 8]],
        mx: &[[f32; 8]],
        my: &[[f32; 8]],
        mz: &[[f32; 8]],
        out_qw: &mut [[f32; 8]],
        out_qx: &mut [[f32; 8]],
        out_qy: &mut [[f32; 8]],
        out_qz: &mut [[f32; 8]],
    ) {
        let all_nwu = self
            .channels
            .iter()
            .all(|c| c.ahrs.convention == FusionConvention::Nwu);
        #[cfg(feature = "rattle")]
        {
            use crate::rattle::KernelSelector;
            if KernelSelector::active() == KernelSelector::Opt && all_nwu {
                crate::rattle::process_bank8_core_opt(
                    &mut self.channels,
                    dt,
                    gx,
                    gy,
                    gz,
                    ax,
                    ay,
                    az,
                    mx,
                    my,
                    mz,
                    out_qw,
                    out_qx,
                    out_qy,
                    out_qz,
                );
                return;
            }
        }

        let frames = dt
            .len()
            .min(gx.len())
            .min(gy.len())
            .min(gz.len())
            .min(ax.len())
            .min(ay.len())
            .min(az.len())
            .min(mx.len())
            .min(my.len())
            .min(mz.len())
            .min(out_qw.len())
            .min(out_qx.len())
            .min(out_qy.len())
            .min(out_qz.len());
        if frames == 0 {
            return;
        }

        #[cfg(target_arch = "x86_64")]
        if all_nwu && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support verified at runtime above; all slices have length >= `frames`.
            unsafe {
                self.process_bank8_core_avx2(
                    frames, dt, gx, gy, gz, ax, ay, az, mx, my, mz, out_qw, out_qx, out_qy, out_qz,
                );
            }
            return;
        }

        for f in 0..frames {
            for ch in 0..8 {
                let p = &mut self.channels[ch];
                let gyro = FusionVector::new(gx[f][ch], gy[f][ch], gz[f][ch]);
                let accel = FusionVector::new(ax[f][ch], ay[f][ch], az[f][ch]);
                let mag = FusionVector::new(mx[f][ch], my[f][ch], mz[f][ch]);
                let gyro_corr = p.bias.update(gyro);
                p.ahrs.set_sample_period(dt[f][ch]);
                p.ahrs.update(gyro_corr, accel, mag);
                let q = p.ahrs.quaternion();
                out_qw[f][ch] = q.w;
                out_qx[f][ch] = q.x;
                out_qy[f][ch] = q.y;
                out_qz[f][ch] = q.z;
            }
        }
    }

    /// Stage 5 Bucket A backport: 256-bit AVX2 SoA 8-channel multi-IMU bank kernel (0 ULP vs scalar).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn process_bank8_core_avx2(
        &mut self,
        frames: usize,
        dt_in: &[[f32; 8]],
        gx_in: &[[f32; 8]],
        gy_in: &[[f32; 8]],
        gz_in: &[[f32; 8]],
        ax_in: &[[f32; 8]],
        ay_in: &[[f32; 8]],
        az_in: &[[f32; 8]],
        mx_in: &[[f32; 8]],
        my_in: &[[f32; 8]],
        mz_in: &[[f32; 8]],
        out_qw: &mut [[f32; 8]],
        out_qx: &mut [[f32; 8]],
        out_qy: &mut [[f32; 8]],
        out_qz: &mut [[f32; 8]],
    ) {
        use std::arch::x86_64::*;

        #[inline(always)]
        unsafe fn load_f(a: &[f32; 8]) -> __m256 {
            unsafe { _mm256_loadu_ps(a.as_ptr()) }
        }
        #[inline(always)]
        unsafe fn store_f(dst: &mut [f32; 8], v: __m256) {
            unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), v) }
        }
        #[inline(always)]
        unsafe fn load_i(a: &[i32; 8]) -> __m256i {
            unsafe { _mm256_loadu_si256(a.as_ptr() as *const __m256i) }
        }
        #[inline(always)]
        unsafe fn store_i(dst: &mut [i32; 8], v: __m256i) {
            unsafe { _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, v) }
        }
        #[inline(always)]
        unsafe fn abs_ps(v: __m256) -> __m256 {
            unsafe { _mm256_andnot_ps(_mm256_set1_ps(-0.0_f32), v) }
        }
        #[inline(always)]
        unsafe fn fast_inv_sqrt_ps(x: __m256) -> __m256 {
            unsafe {
                let b = _mm256_castps_si256(x);
                let shifted = _mm256_srai_epi32(b, 1);
                let magic = _mm256_sub_epi32(_mm256_set1_epi32(0x5F1F_1412_i32), shifted);
                let y = _mm256_castsi256_ps(magic);
                let c1 = _mm256_set1_ps(1.69000231_f32);
                let c2 = _mm256_set1_ps(0.714158168_f32);
                let p = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(c2, x), y), y);
                _mm256_mul_ps(y, _mm256_sub_ps(c1, p))
            }
        }
        #[inline(always)]
        unsafe fn vec_norm_ps(x: __m256, y: __m256, z: __m256) -> (__m256, __m256, __m256) {
            unsafe {
                let nsq = _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(x, x), _mm256_mul_ps(y, y)),
                    _mm256_mul_ps(z, z),
                );
                let inv = fast_inv_sqrt_ps(nsq);
                (
                    _mm256_mul_ps(x, inv),
                    _mm256_mul_ps(y, inv),
                    _mm256_mul_ps(z, inv),
                )
            }
        }
        #[inline(always)]
        unsafe fn residual_ps(
            sx: __m256,
            sy: __m256,
            sz: __m256,
            rx: __m256,
            ry: __m256,
            rz: __m256,
        ) -> (__m256, __m256, __m256) {
            unsafe {
                let zero = _mm256_setzero_ps();
                let dot = _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(sx, rx), _mm256_mul_ps(sy, ry)),
                    _mm256_mul_ps(sz, rz),
                );
                let cx = _mm256_sub_ps(_mm256_mul_ps(sy, rz), _mm256_mul_ps(sz, ry));
                let cy = _mm256_sub_ps(_mm256_mul_ps(sz, rx), _mm256_mul_ps(sx, rz));
                let cz = _mm256_sub_ps(_mm256_mul_ps(sx, ry), _mm256_mul_ps(sy, rx));
                let (cnx, cny, cnz) = vec_norm_ps(cx, cy, cz);
                let dot_pos = _mm256_cmp_ps::<_CMP_GT_OQ>(dot, zero);
                let c_zero = _mm256_and_ps(
                    _mm256_and_ps(
                        _mm256_cmp_ps::<_CMP_EQ_OQ>(cx, zero),
                        _mm256_cmp_ps::<_CMP_EQ_OQ>(cy, zero),
                    ),
                    _mm256_cmp_ps::<_CMP_EQ_OQ>(cz, zero),
                );
                let nx = _mm256_blendv_ps(_mm256_blendv_ps(cnx, zero, c_zero), cx, dot_pos);
                let ny = _mm256_blendv_ps(_mm256_blendv_ps(cny, zero, c_zero), cy, dot_pos);
                let nz = _mm256_blendv_ps(_mm256_blendv_ps(cnz, zero, c_zero), cz, dot_pos);
                (nx, ny, nz)
            }
        }
        #[inline(always)]
        unsafe fn select_i(mask: __m256i, t: __m256i, f: __m256i) -> __m256i {
            unsafe { _mm256_blendv_epi8(f, t, mask) }
        }
        #[inline(always)]
        unsafe fn select_f(mask: __m256, t: __m256, f: __m256) -> __m256 {
            unsafe { _mm256_blendv_ps(f, t, mask) }
        }
        #[inline(always)]
        unsafe fn lt_u32(a: __m256i, b: __m256i) -> __m256i {
            unsafe {
                let sign = _mm256_set1_epi32(i32::MIN);
                _mm256_cmpgt_epi32(_mm256_xor_si256(b, sign), _mm256_xor_si256(a, sign))
            }
        }

        let mut b_thresh_a = [0.0_f32; 8];
        let mut b_coeff_a = [0.0_f32; 8];
        let mut b_ox_a = [0.0_f32; 8];
        let mut b_oy_a = [0.0_f32; 8];
        let mut b_oz_a = [0.0_f32; 8];
        let mut b_timeout_a = [0_i32; 8];
        let mut b_timer_a = [0_i32; 8];

        let mut a_gain_a = [0.0_f32; 8];
        let mut a_sgr_a = [0.0_f32; 8];
        let mut a_ov_thr_a = [0.0_f32; 8];
        let mut a_acc_rej_a = [0.0_f32; 8];
        let mut a_mag_rej_a = [0.0_f32; 8];
        let mut qw_a = [0.0_f32; 8];
        let mut qx_a = [0.0_f32; 8];
        let mut qy_a = [0.0_f32; 8];
        let mut qz_a = [0.0_f32; 8];
        let mut s_gain_a = [0.0_f32; 8];

        let mut ov_en_a = [0_i32; 8];
        let mut timeout_a = [0_i32; 8];
        let mut startup_a = [0_i32; 8];
        let mut ov_rec_a = [0_i32; 8];
        let mut acc_trig_a = [0_i32; 8];
        let mut acc_thresh_a = [0_i32; 8];
        let mut acc_ign_a = [0_i32; 8];
        let mut mag_trig_a = [0_i32; 8];
        let mut mag_thresh_a = [0_i32; 8];
        let mut mag_ign_a = [0_i32; 8];

        for ch in 0..8 {
            let p = &self.channels[ch];
            b_thresh_a[ch] = p.bias.settings.stationary_threshold;
            b_coeff_a[ch] = p.bias.filter_coefficient;
            b_ox_a[ch] = p.bias.offset.x;
            b_oy_a[ch] = p.bias.offset.y;
            b_oz_a[ch] = p.bias.offset.z;
            b_timeout_a[ch] = p.bias.timeout as i32;
            b_timer_a[ch] = p.bias.timer as i32;

            a_gain_a[ch] = p.ahrs.gain;
            a_sgr_a[ch] = p.ahrs.startup_gain_rate;
            a_ov_thr_a[ch] = p.ahrs.overrange_threshold;
            a_acc_rej_a[ch] = p.ahrs.acceleration_rejection;
            a_mag_rej_a[ch] = p.ahrs.magnetic_rejection;
            qw_a[ch] = p.ahrs.quaternion.w;
            qx_a[ch] = p.ahrs.quaternion.x;
            qy_a[ch] = p.ahrs.quaternion.y;
            qz_a[ch] = p.ahrs.quaternion.z;
            s_gain_a[ch] = p.ahrs.startup_gain;

            ov_en_a[ch] = if p.ahrs.overrange_enabled { -1 } else { 0 };
            timeout_a[ch] = p.ahrs.rejection_timeout;
            startup_a[ch] = if p.ahrs.startup { -1 } else { 0 };
            ov_rec_a[ch] = if p.ahrs.overrange_recovery { -1 } else { 0 };
            acc_trig_a[ch] = p.ahrs.acceleration_recovery_trigger;
            acc_thresh_a[ch] = p.ahrs.acceleration_recovery_threshold;
            acc_ign_a[ch] = if p.ahrs.accelerometer_ignored { -1 } else { 0 };
            mag_trig_a[ch] = p.ahrs.magnetic_recovery_trigger;
            mag_thresh_a[ch] = p.ahrs.magnetic_recovery_threshold;
            mag_ign_a[ch] = if p.ahrs.magnetometer_ignored { -1 } else { 0 };
        }

        let zero_f = _mm256_setzero_ps();
        let half_f = _mm256_set1_ps(0.5_f32);
        let init_sg_f = _mm256_set1_ps(INITIAL_STARTUP_GAIN);
        let half_deg_to_rad = _mm256_set1_ps(HALF_DEG_TO_RAD);
        let zero_i = _mm256_setzero_si256();
        let one_i = _mm256_set1_epi32(1);
        let nine_i = _mm256_set1_epi32(9);
        let all_ones_i = _mm256_set1_epi32(-1);

        let mut b_ox = unsafe { load_f(&b_ox_a) };
        let mut b_oy = unsafe { load_f(&b_oy_a) };
        let mut b_oz = unsafe { load_f(&b_oz_a) };
        let mut b_timer = unsafe { load_i(&b_timer_a) };

        let mut qw = unsafe { load_f(&qw_a) };
        let mut qx = unsafe { load_f(&qx_a) };
        let mut qy = unsafe { load_f(&qy_a) };
        let mut qz = unsafe { load_f(&qz_a) };

        let mut s_gain = unsafe { load_f(&s_gain_a) };
        let mut startup = unsafe { load_i(&startup_a) };
        let mut ov_rec = unsafe { load_i(&ov_rec_a) };
        let mut acc_trig = unsafe { load_i(&acc_trig_a) };
        let mut acc_thresh = unsafe { load_i(&acc_thresh_a) };
        let mut acc_ign = unsafe { load_i(&acc_ign_a) };
        let mut mag_trig = unsafe { load_i(&mag_trig_a) };
        let mut mag_thresh = unsafe { load_i(&mag_thresh_a) };
        let mut mag_ign = unsafe { load_i(&mag_ign_a) };

        for f in 0..frames {
            let dt_v = unsafe { load_f(&dt_in[f]) };
            let gx = unsafe { load_f(&gx_in[f]) };
            let gy = unsafe { load_f(&gy_in[f]) };
            let gz = unsafe { load_f(&gz_in[f]) };
            let ax_v = unsafe { load_f(&ax_in[f]) };
            let ay_v = unsafe { load_f(&ay_in[f]) };
            let az_v = unsafe { load_f(&az_in[f]) };
            let mx = unsafe { load_f(&mx_in[f]) };
            let my = unsafe { load_f(&my_in[f]) };
            let mz = unsafe { load_f(&mz_in[f]) };

            // 1. Branchless 8-lane Bias update
            let gcx = _mm256_sub_ps(gx, b_ox);
            let gcy = _mm256_sub_ps(gy, b_oy);
            let gcz = _mm256_sub_ps(gz, b_oz);
            let b_thresh = unsafe { load_f(&b_thresh_a) };
            let moving_f = _mm256_or_ps(
                _mm256_or_ps(
                    _mm256_cmp_ps::<_CMP_GT_OQ>(unsafe { abs_ps(gcx) }, b_thresh),
                    _mm256_cmp_ps::<_CMP_GT_OQ>(unsafe { abs_ps(gcy) }, b_thresh),
                ),
                _mm256_cmp_ps::<_CMP_GT_OQ>(unsafe { abs_ps(gcz) }, b_thresh),
            );
            let moving = _mm256_castps_si256(moving_f);
            let not_moving = _mm256_andnot_si256(moving, all_ones_i);
            let counting =
                _mm256_and_si256(not_moving, unsafe { lt_u32(b_timer, load_i(&b_timeout_a)) });
            let updating = _mm256_andnot_si256(counting, not_moving);
            let upd_f = _mm256_castsi256_ps(updating);
            b_timer = unsafe {
                select_i(
                    moving,
                    zero_i,
                    select_i(counting, _mm256_add_epi32(b_timer, one_i), b_timer),
                )
            };
            let b_coeff = unsafe { load_f(&b_coeff_a) };
            b_ox = unsafe {
                select_f(
                    upd_f,
                    _mm256_add_ps(b_ox, _mm256_mul_ps(gcx, b_coeff)),
                    b_ox,
                )
            };
            b_oy = unsafe {
                select_f(
                    upd_f,
                    _mm256_add_ps(b_oy, _mm256_mul_ps(gcy, b_coeff)),
                    b_oy,
                )
            };
            b_oz = unsafe {
                select_f(
                    upd_f,
                    _mm256_add_ps(b_oz, _mm256_mul_ps(gcz, b_coeff)),
                    b_oz,
                )
            };

            // 2. Branchless 8-lane Overrange + SoftRestart
            let a_ov_thr = unsafe { load_f(&a_ov_thr_a) };
            let in_range_f = _mm256_and_ps(
                _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_LE_OQ>(unsafe { abs_ps(gcx) }, a_ov_thr),
                    _mm256_cmp_ps::<_CMP_LE_OQ>(unsafe { abs_ps(gcy) }, a_ov_thr),
                ),
                _mm256_cmp_ps::<_CMP_LE_OQ>(unsafe { abs_ps(gcz) }, a_ov_thr),
            );
            let over =
                _mm256_andnot_si256(_mm256_castps_si256(in_range_f), unsafe { load_i(&ov_en_a) });
            let over_f = _mm256_castsi256_ps(over);
            let timeout = unsafe { load_i(&timeout_a) };
            startup = _mm256_or_si256(over, startup);
            s_gain = unsafe { select_f(over_f, init_sg_f, s_gain) };
            ov_rec = _mm256_or_si256(over, ov_rec);
            acc_trig = unsafe { select_i(over, zero_i, acc_trig) };
            acc_thresh = unsafe { select_i(over, timeout, acc_thresh) };
            mag_trig = unsafe { select_i(over, zero_i, mag_trig) };
            mag_thresh = unsafe { select_i(over, timeout, mag_thresh) };

            // 3. Branchless 8-lane Startup gain ramp
            let a_gain = unsafe { load_f(&a_gain_a) };
            let next_sg = _mm256_sub_ps(s_gain, unsafe { load_f(&a_sgr_a) });
            s_gain = unsafe { select_f(_mm256_castsi256_ps(startup), next_sg, s_gain) };
            let still_startup = _mm256_and_si256(
                startup,
                _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GT_OQ>(next_sg, a_gain)),
            );
            let finished_startup = _mm256_andnot_si256(still_startup, startup);
            let gain_eff = unsafe { select_f(_mm256_castsi256_ps(still_startup), next_sg, a_gain) };
            startup = still_startup;
            ov_rec = _mm256_andnot_si256(finished_startup, ov_rec);

            // 4. Shared NWU half_gravity & half_west
            let qw2_mh = _mm256_sub_ps(_mm256_mul_ps(qw, qw), half_f);
            let qy_qz = _mm256_mul_ps(qy, qz);
            let qw_qx = _mm256_mul_ps(qw, qx);
            let hg_x = _mm256_sub_ps(_mm256_mul_ps(qx, qz), _mm256_mul_ps(qw, qy));
            let hg_y = _mm256_add_ps(qy_qz, qw_qx);
            let hg_z = _mm256_add_ps(qw2_mh, _mm256_mul_ps(qz, qz));

            // 5. Branchless 8-lane Inclination feedback
            let acc_zero_f = _mm256_and_ps(
                _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_EQ_OQ>(ax_v, zero_f),
                    _mm256_cmp_ps::<_CMP_EQ_OQ>(ay_v, zero_f),
                ),
                _mm256_cmp_ps::<_CMP_EQ_OQ>(az_v, zero_f),
            );
            let acc_nz = _mm256_andnot_si256(_mm256_castps_si256(acc_zero_f), all_ones_i);
            let (anx, any, anz) = unsafe { vec_norm_ps(ax_v, ay_v, az_v) };
            let (arx, ary, arz) = unsafe { residual_ps(anx, any, anz, hg_x, hg_y, hg_z) };
            let ar_nsq = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(arx, arx), _mm256_mul_ps(ary, ary)),
                _mm256_mul_ps(arz, arz),
            );
            let acc_ok = _mm256_or_si256(
                startup,
                _mm256_castps_si256(_mm256_cmp_ps::<_CMP_LE_OQ>(ar_nsq, unsafe {
                    load_f(&a_acc_rej_a)
                })),
            );
            let at_raw = unsafe {
                select_i(
                    acc_ok,
                    _mm256_sub_epi32(acc_trig, nine_i),
                    _mm256_add_epi32(acc_trig, one_i),
                )
            };
            let acc_rec = _mm256_cmpgt_epi32(at_raw, acc_thresh);
            acc_thresh =
                unsafe { select_i(acc_nz, select_i(acc_rec, zero_i, timeout), acc_thresh) };
            let acc_used = _mm256_and_si256(acc_nz, _mm256_or_si256(acc_ok, acc_rec));
            acc_ign = _mm256_andnot_si256(acc_used, all_ones_i);
            acc_trig = unsafe {
                select_i(
                    acc_nz,
                    _mm256_min_epi32(_mm256_max_epi32(at_raw, zero_i), timeout),
                    acc_trig,
                )
            };
            let acc_used_f = _mm256_castsi256_ps(acc_used);
            let hi_x = unsafe { select_f(acc_used_f, arx, zero_f) };
            let hi_y = unsafe { select_f(acc_used_f, ary, zero_f) };
            let hi_z = unsafe { select_f(acc_used_f, arz, zero_f) };

            // 6. Branchless 8-lane Heading feedback
            let mag_zero_f = _mm256_and_ps(
                _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_EQ_OQ>(mx, zero_f),
                    _mm256_cmp_ps::<_CMP_EQ_OQ>(my, zero_f),
                ),
                _mm256_cmp_ps::<_CMP_EQ_OQ>(mz, zero_f),
            );
            let mag_nz = _mm256_andnot_si256(_mm256_castps_si256(mag_zero_f), all_ones_i);
            let hw_x = _mm256_add_ps(_mm256_mul_ps(qx, qy), _mm256_mul_ps(qw, qz));
            let hw_y = _mm256_add_ps(qw2_mh, _mm256_mul_ps(qy, qy));
            let hw_z = _mm256_sub_ps(qy_qz, qw_qx);
            let cx = _mm256_sub_ps(_mm256_mul_ps(hg_y, mz), _mm256_mul_ps(hg_z, my));
            let cy = _mm256_sub_ps(_mm256_mul_ps(hg_z, mx), _mm256_mul_ps(hg_x, mz));
            let cz = _mm256_sub_ps(_mm256_mul_ps(hg_x, my), _mm256_mul_ps(hg_y, mx));
            let (mnx, mny, mnz) = unsafe { vec_norm_ps(cx, cy, cz) };
            let (mrx, mry, mrz) = unsafe { residual_ps(mnx, mny, mnz, hw_x, hw_y, hw_z) };
            let mr_nsq = _mm256_add_ps(
                _mm256_add_ps(_mm256_mul_ps(mrx, mrx), _mm256_mul_ps(mry, mry)),
                _mm256_mul_ps(mrz, mrz),
            );
            let mag_ok = _mm256_or_si256(
                startup,
                _mm256_castps_si256(_mm256_cmp_ps::<_CMP_LE_OQ>(mr_nsq, unsafe {
                    load_f(&a_mag_rej_a)
                })),
            );
            let mt_raw = unsafe {
                select_i(
                    mag_ok,
                    _mm256_sub_epi32(mag_trig, nine_i),
                    _mm256_add_epi32(mag_trig, one_i),
                )
            };
            let mag_rec = _mm256_cmpgt_epi32(mt_raw, mag_thresh);
            mag_thresh =
                unsafe { select_i(mag_nz, select_i(mag_rec, zero_i, timeout), mag_thresh) };
            let mag_used = _mm256_and_si256(mag_nz, _mm256_or_si256(mag_ok, mag_rec));
            mag_ign = _mm256_andnot_si256(mag_used, all_ones_i);
            mag_trig = unsafe {
                select_i(
                    mag_nz,
                    _mm256_min_epi32(_mm256_max_epi32(mt_raw, zero_i), timeout),
                    mag_trig,
                )
            };
            let mag_used_f = _mm256_castsi256_ps(mag_used);
            let hh_x = unsafe { select_f(mag_used_f, mrx, zero_f) };
            let hh_y = unsafe { select_f(mag_used_f, mry, zero_f) };
            let hh_z = unsafe { select_f(mag_used_f, mrz, zero_f) };

            // 7. 8-lane Quaternion integration & fast_inv_sqrt renormalization
            let vx = _mm256_mul_ps(
                _mm256_add_ps(
                    _mm256_mul_ps(gcx, half_deg_to_rad),
                    _mm256_mul_ps(_mm256_add_ps(hi_x, hh_x), gain_eff),
                ),
                dt_v,
            );
            let vy = _mm256_mul_ps(
                _mm256_add_ps(
                    _mm256_mul_ps(gcy, half_deg_to_rad),
                    _mm256_mul_ps(_mm256_add_ps(hi_y, hh_y), gain_eff),
                ),
                dt_v,
            );
            let vz = _mm256_mul_ps(
                _mm256_add_ps(
                    _mm256_mul_ps(gcz, half_deg_to_rad),
                    _mm256_mul_ps(_mm256_add_ps(hi_z, hh_z), gain_eff),
                ),
                dt_v,
            );

            let neg_qx = _mm256_xor_ps(qx, _mm256_set1_ps(-0.0_f32));
            let qw_u = _mm256_add_ps(
                qw,
                _mm256_sub_ps(
                    _mm256_sub_ps(_mm256_mul_ps(neg_qx, vx), _mm256_mul_ps(qy, vy)),
                    _mm256_mul_ps(qz, vz),
                ),
            );
            let qx_u = _mm256_add_ps(
                qx,
                _mm256_sub_ps(
                    _mm256_add_ps(_mm256_mul_ps(qw, vx), _mm256_mul_ps(qy, vz)),
                    _mm256_mul_ps(qz, vy),
                ),
            );
            let qy_u = _mm256_add_ps(
                qy,
                _mm256_add_ps(
                    _mm256_sub_ps(_mm256_mul_ps(qw, vy), _mm256_mul_ps(qx, vz)),
                    _mm256_mul_ps(qz, vx),
                ),
            );
            let qz_u = _mm256_add_ps(
                qz,
                _mm256_sub_ps(
                    _mm256_add_ps(_mm256_mul_ps(qw, vz), _mm256_mul_ps(qx, vy)),
                    _mm256_mul_ps(qy, vx),
                ),
            );

            let q_nsq = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(qw_u, qw_u), _mm256_mul_ps(qx_u, qx_u)),
                    _mm256_mul_ps(qy_u, qy_u),
                ),
                _mm256_mul_ps(qz_u, qz_u),
            );
            let inv_q = unsafe { fast_inv_sqrt_ps(q_nsq) };
            qw = _mm256_mul_ps(qw_u, inv_q);
            qx = _mm256_mul_ps(qx_u, inv_q);
            qy = _mm256_mul_ps(qy_u, inv_q);
            qz = _mm256_mul_ps(qz_u, inv_q);

            unsafe {
                store_f(&mut out_qw[f], qw);
                store_f(&mut out_qx[f], qx);
                store_f(&mut out_qy[f], qy);
                store_f(&mut out_qz[f], qz);
            }
        }

        unsafe {
            store_f(&mut b_ox_a, b_ox);
            store_f(&mut b_oy_a, b_oy);
            store_f(&mut b_oz_a, b_oz);
            store_i(&mut b_timer_a, b_timer);
            store_f(&mut qw_a, qw);
            store_f(&mut qx_a, qx);
            store_f(&mut qy_a, qy);
            store_f(&mut qz_a, qz);
            store_f(&mut s_gain_a, s_gain);
            store_i(&mut startup_a, startup);
            store_i(&mut ov_rec_a, ov_rec);
            store_i(&mut acc_trig_a, acc_trig);
            store_i(&mut acc_thresh_a, acc_thresh);
            store_i(&mut acc_ign_a, acc_ign);
            store_i(&mut mag_trig_a, mag_trig);
            store_i(&mut mag_thresh_a, mag_thresh);
            store_i(&mut mag_ign_a, mag_ign);
        }

        let last = frames - 1;
        for ch in 0..8 {
            let p = &mut self.channels[ch];
            p.bias.offset = FusionVector::new(b_ox_a[ch], b_oy_a[ch], b_oz_a[ch]);
            p.bias.timer = b_timer_a[ch] as u32;
            p.ahrs.sample_period = dt_in[last][ch];
            p.ahrs.quaternion = FusionQuaternion::new(qw_a[ch], qx_a[ch], qy_a[ch], qz_a[ch]);
            p.ahrs.accelerometer =
                FusionVector::new(ax_in[last][ch], ay_in[last][ch], az_in[last][ch]);
            p.ahrs.startup_gain = s_gain_a[ch];
            p.ahrs.startup = startup_a[ch] != 0;
            p.ahrs.overrange_recovery = ov_rec_a[ch] != 0;
            p.ahrs.acceleration_recovery_trigger = acc_trig_a[ch];
            p.ahrs.acceleration_recovery_threshold = acc_thresh_a[ch];
            p.ahrs.accelerometer_ignored = acc_ign_a[ch] != 0;
            p.ahrs.magnetic_recovery_trigger = mag_trig_a[ch];
            p.ahrs.magnetic_recovery_threshold = mag_thresh_a[ch];
            p.ahrs.magnetometer_ignored = mag_ign_a[ch] != 0;
        }
    }
}
