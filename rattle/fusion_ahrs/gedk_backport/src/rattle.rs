//! Opt-in Rattle FFI dispatch (`--features rattle`) controlled by `FUSION_AHRS_RATTLE`.
//! The default Cargo build omits this module and has zero Bazel/Rattle/CDylib dependency.

use crate::ahrs::FusionAhrs;
use crate::bias::FusionBias;
use crate::compass::fusion_compass;
use crate::math::{
    FusionQuaternion, FusionVector, fusion_arc_sin, fusion_quaternion_to_euler,
    fusion_radians_to_degrees,
};
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelSelector {
    Rust,
    Quat,
    Ahrs,
    All,
    Opt,
}

impl KernelSelector {
    pub fn active() -> Self {
        static SELECTED: OnceLock<KernelSelector> = OnceLock::new();
        *SELECTED.get_or_init(|| match std::env::var("FUSION_AHRS_RATTLE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("all") => Self::All,
            Ok("rust") => Self::Rust,
            Ok("quat") => Self::Quat,
            Ok("ahrs") => Self::Ahrs,
            Ok("opt") => Self::Opt,
            other => {
                panic!("FUSION_AHRS_RATTLE must be rust, quat, ahrs, all, or opt (got {other:?})")
            }
        })
    }
}

unsafe extern "C" {
    fn fusion_quat_project_accel_block(
        qs: *const [f32; 4],
        qs_len: usize,
        accels: *const [f32; 3],
        accels_len: usize,
        convention: u32,
        lin_out: *mut [f32; 3],
        lin_out_len: usize,
        earth_out: *mut [f32; 3],
        earth_out_len: usize,
    );

    fn fusion_ahrs_process_core_block(
        bias_f: &mut [f32; 5],
        bias_u: &mut [u32; 2],
        ahrs_f: &mut [f32; 20],
        ahrs_i: &mut [i32; 11],
        inputs: *const [f32; 10],
        inputs_len: usize,
        out: *mut [f32; 13],
        out_len: usize,
    );

    fn fusion_ahrs_process_telemetry_alg_block(
        bias_f: &mut [f32; 5],
        bias_u: &mut [u32; 2],
        ahrs_f: &mut [f32; 20],
        ahrs_i: &mut [i32; 11],
        inputs: *const [f32; 10],
        inputs_len: usize,
        out: *mut [f32; 27],
        out_len: usize,
    );

    fn fusion_opt_process_core_block(
        bias_f: &mut [f32; 5],
        bias_u: &mut [u32; 2],
        ahrs_f: &mut [f32; 20],
        ahrs_i: &mut [i32; 11],
        inputs: *const [f32; 10],
        inputs_len: usize,
        out: *mut [f32; 13],
        out_len: usize,
    );

    fn fusion_opt_process_telemetry_alg_block(
        bias_f: &mut [f32; 5],
        bias_u: &mut [u32; 2],
        ahrs_f: &mut [f32; 20],
        ahrs_i: &mut [i32; 11],
        inputs: *const [f32; 10],
        inputs_len: usize,
        out: *mut [f32; 27],
        out_len: usize,
    );

    fn fusion_opt_process_bank8_core(
        bias_f: &mut [[f32; 8]; 5],
        bias_u: &mut [[u32; 8]; 2],
        ahrs_f: &mut [[f32; 8]; 20],
        ahrs_i: &mut [[i32; 8]; 11],
        dt_in: *const [f32; 8],
        dt_len: usize,
        gx_in: *const [f32; 8],
        gx_len: usize,
        gy_in: *const [f32; 8],
        gy_len: usize,
        gz_in: *const [f32; 8],
        gz_len: usize,
        ax_in: *const [f32; 8],
        ax_len: usize,
        ay_in: *const [f32; 8],
        ay_len: usize,
        az_in: *const [f32; 8],
        az_len: usize,
        mx_in: *const [f32; 8],
        mx_len: usize,
        my_in: *const [f32; 8],
        my_len: usize,
        mz_in: *const [f32; 8],
        mz_len: usize,
        out_qw: *mut [f32; 8],
        out_qw_len: usize,
        out_qx: *mut [f32; 8],
        out_qx_len: usize,
        out_qy: *mut [f32; 8],
        out_qy_len: usize,
        out_qz: *mut [f32; 8],
        out_qz_len: usize,
    );
}

#[inline]
pub(crate) fn pack_bias(bias: &FusionBias) -> ([f32; 5], [u32; 2]) {
    (
        [
            bias.settings.stationary_threshold,
            bias.filter_coefficient,
            bias.offset.x,
            bias.offset.y,
            bias.offset.z,
        ],
        [bias.timeout, bias.timer],
    )
}

#[inline]
pub(crate) fn unpack_bias(bias: &mut FusionBias, bf: &[f32; 5], bu: &[u32; 2]) {
    bias.offset = FusionVector::new(bf[2], bf[3], bf[4]);
    bias.timer = bu[1];
}

#[inline]
pub(crate) fn pack_ahrs(ahrs: &FusionAhrs) -> ([f32; 20], [i32; 11]) {
    (
        [
            ahrs.sample_period,
            ahrs.gain,
            ahrs.startup_gain_rate,
            ahrs.overrange_threshold,
            ahrs.acceleration_rejection,
            ahrs.magnetic_rejection,
            ahrs.quaternion.w,
            ahrs.quaternion.x,
            ahrs.quaternion.y,
            ahrs.quaternion.z,
            ahrs.accelerometer.x,
            ahrs.accelerometer.y,
            ahrs.accelerometer.z,
            ahrs.startup_gain,
            ahrs.half_accelerometer_residual.x,
            ahrs.half_accelerometer_residual.y,
            ahrs.half_accelerometer_residual.z,
            ahrs.half_magnetometer_residual.x,
            ahrs.half_magnetometer_residual.y,
            ahrs.half_magnetometer_residual.z,
        ],
        [
            ahrs.convention.as_u32() as i32,
            if ahrs.overrange_enabled { 1 } else { 0 },
            ahrs.rejection_timeout,
            if ahrs.startup { 1 } else { 0 },
            if ahrs.overrange_recovery { 1 } else { 0 },
            ahrs.acceleration_recovery_trigger,
            ahrs.acceleration_recovery_threshold,
            if ahrs.accelerometer_ignored { 1 } else { 0 },
            ahrs.magnetic_recovery_trigger,
            ahrs.magnetic_recovery_threshold,
            if ahrs.magnetometer_ignored { 1 } else { 0 },
        ],
    )
}

#[inline]
pub(crate) fn unpack_ahrs(ahrs: &mut FusionAhrs, af: &[f32; 20], ai: &[i32; 11]) {
    ahrs.sample_period = af[0];
    ahrs.quaternion = FusionQuaternion::new(af[6], af[7], af[8], af[9]);
    ahrs.accelerometer = FusionVector::new(af[10], af[11], af[12]);
    ahrs.startup_gain = af[13];
    ahrs.half_accelerometer_residual = FusionVector::new(af[14], af[15], af[16]);
    ahrs.half_magnetometer_residual = FusionVector::new(af[17], af[18], af[19]);

    ahrs.startup = ai[3] != 0;
    ahrs.overrange_recovery = ai[4] != 0;
    ahrs.acceleration_recovery_trigger = ai[5];
    ahrs.acceleration_recovery_threshold = ai[6];
    ahrs.accelerometer_ignored = ai[7] != 0;
    ahrs.magnetic_recovery_trigger = ai[8];
    ahrs.magnetic_recovery_threshold = ai[9];
    ahrs.magnetometer_ignored = ai[10] != 0;
}

pub(crate) fn project_accel_block(
    qs: &[[f32; 4]],
    accels: &[[f32; 3]],
    convention: u32,
    lin_out: &mut [[f32; 3]],
    earth_out: &mut [[f32; 3]],
) {
    // SAFETY: All slices are live, mutually disjoint, and borrowed only for the duration of the call.
    unsafe {
        fusion_quat_project_accel_block(
            qs.as_ptr(),
            qs.len(),
            accels.as_ptr(),
            accels.len(),
            convention,
            lin_out.as_mut_ptr(),
            lin_out.len(),
            earth_out.as_mut_ptr(),
            earth_out.len(),
        );
    }
}

pub(crate) fn process_core_block_base(
    bias: &mut FusionBias,
    ahrs: &mut FusionAhrs,
    inputs: &[[f32; 10]],
    out: &mut [[f32; 13]],
) {
    let (mut bf, mut bu) = pack_bias(bias);
    let (mut af, mut ai) = pack_ahrs(ahrs);
    // SAFETY: State arrays and input/output slices are live and disjoint.
    unsafe {
        fusion_ahrs_process_core_block(
            &mut bf,
            &mut bu,
            &mut af,
            &mut ai,
            inputs.as_ptr(),
            inputs.len(),
            out.as_mut_ptr(),
            out.len(),
        );
    }
    unpack_bias(bias, &bf, &bu);
    unpack_ahrs(ahrs, &af, &ai);
}

pub(crate) fn process_telemetry_block_base(
    bias: &mut FusionBias,
    ahrs: &mut FusionAhrs,
    inputs: &[[f32; 10]],
    out: &mut [[f32; 27]],
) {
    let (mut bf, mut bu) = pack_bias(bias);
    let (mut af, mut ai) = pack_ahrs(ahrs);
    let convention = ahrs.convention;
    // SAFETY: State arrays and input/output slices are live and disjoint.
    unsafe {
        fusion_ahrs_process_telemetry_alg_block(
            &mut bf,
            &mut bu,
            &mut af,
            &mut ai,
            inputs.as_ptr(),
            inputs.len(),
            out.as_mut_ptr(),
            out.len(),
        );
    }
    unpack_bias(bias, &bf, &bu);
    unpack_ahrs(ahrs, &af, &ai);

    // Finish the transcendental columns (Euler angles, tilt-compensated compass, error asin).
    let n = inputs.len().min(out.len());
    for i in 0..n {
        let q = FusionQuaternion::new(out[i][3], out[i][4], out[i][5], out[i][6]);
        let euler = fusion_quaternion_to_euler(q);
        out[i][7] = euler.roll;
        out[i][8] = euler.pitch;
        out[i][9] = euler.yaw;

        let accel = FusionVector::new(inputs[i][4], inputs[i][5], inputs[i][6]);
        let mag = FusionVector::new(inputs[i][7], inputs[i][8], inputs[i][9]);
        out[i][16] = fusion_compass(accel, mag, convention);
        out[i][17] = fusion_radians_to_degrees(fusion_arc_sin(out[i][17]));
        out[i][20] = fusion_radians_to_degrees(fusion_arc_sin(out[i][20]));
    }
}

pub(crate) fn process_core_block_opt(
    bias: &mut FusionBias,
    ahrs: &mut FusionAhrs,
    inputs: &[[f32; 10]],
    out: &mut [[f32; 13]],
) {
    let (mut bf, mut bu) = pack_bias(bias);
    let (mut af, mut ai) = pack_ahrs(ahrs);
    // SAFETY: State arrays and input/output slices are live and disjoint.
    unsafe {
        fusion_opt_process_core_block(
            &mut bf,
            &mut bu,
            &mut af,
            &mut ai,
            inputs.as_ptr(),
            inputs.len(),
            out.as_mut_ptr(),
            out.len(),
        );
    }
    unpack_bias(bias, &bf, &bu);
    unpack_ahrs(ahrs, &af, &ai);
}

pub(crate) fn process_telemetry_block_opt(
    bias: &mut FusionBias,
    ahrs: &mut FusionAhrs,
    inputs: &[[f32; 10]],
    out: &mut [[f32; 27]],
) {
    let (mut bf, mut bu) = pack_bias(bias);
    let (mut af, mut ai) = pack_ahrs(ahrs);
    let convention = ahrs.convention;
    let n = inputs.len().min(out.len());
    // Tile in L1-resident chunks of 256 frames so `out[i]` stays hot in L1d across the
    // Rattle algebraic pass and the host transcendental pass.
    const TILE: usize = 256;
    let mut start = 0;
    while start < n {
        let end = (start + TILE).min(n);
        let in_tile = &inputs[start..end];
        let out_tile = &mut out[start..end];
        // SAFETY: State arrays and input/output tile slices are live and disjoint.
        unsafe {
            fusion_opt_process_telemetry_alg_block(
                &mut bf,
                &mut bu,
                &mut af,
                &mut ai,
                in_tile.as_ptr(),
                in_tile.len(),
                out_tile.as_mut_ptr(),
                out_tile.len(),
            );
        }
        for i in 0..in_tile.len() {
            let q = FusionQuaternion::new(
                out_tile[i][3],
                out_tile[i][4],
                out_tile[i][5],
                out_tile[i][6],
            );
            let euler = fusion_quaternion_to_euler(q);
            out_tile[i][7] = euler.roll;
            out_tile[i][8] = euler.pitch;
            out_tile[i][9] = euler.yaw;

            let accel = FusionVector::new(in_tile[i][4], in_tile[i][5], in_tile[i][6]);
            let mag = FusionVector::new(in_tile[i][7], in_tile[i][8], in_tile[i][9]);
            out_tile[i][16] = fusion_compass(accel, mag, convention);
            out_tile[i][17] = fusion_radians_to_degrees(fusion_arc_sin(out_tile[i][17]));
            out_tile[i][20] = fusion_radians_to_degrees(fusion_arc_sin(out_tile[i][20]));
        }
        start = end;
    }
    unpack_bias(bias, &bf, &bu);
    unpack_ahrs(ahrs, &af, &ai);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn process_bank8_core_opt(
    channels: &mut [crate::pipeline::FusionPipeline; 8],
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
    let mut bf = [[0.0_f32; 8]; 5];
    let mut bu = [[0_u32; 8]; 2];
    let mut af = [[0.0_f32; 8]; 20];
    let mut ai = [[0_i32; 8]; 11];
    for ch in 0..8 {
        let (cbf, cbu) = pack_bias(&channels[ch].bias);
        let (caf, cai) = pack_ahrs(&channels[ch].ahrs);
        for k in 0..5 {
            bf[k][ch] = cbf[k];
        }
        for k in 0..2 {
            bu[k][ch] = cbu[k];
        }
        for k in 0..20 {
            af[k][ch] = caf[k];
        }
        for k in 0..11 {
            ai[k][ch] = cai[k];
        }
    }
    // SAFETY: All SoA state arrays and slices are live and mutually disjoint.
    unsafe {
        fusion_opt_process_bank8_core(
            &mut bf,
            &mut bu,
            &mut af,
            &mut ai,
            dt.as_ptr(),
            dt.len(),
            gx.as_ptr(),
            gx.len(),
            gy.as_ptr(),
            gy.len(),
            gz.as_ptr(),
            gz.len(),
            ax.as_ptr(),
            ax.len(),
            ay.as_ptr(),
            ay.len(),
            az.as_ptr(),
            az.len(),
            mx.as_ptr(),
            mx.len(),
            my.as_ptr(),
            my.len(),
            mz.as_ptr(),
            mz.len(),
            out_qw.as_mut_ptr(),
            out_qw.len(),
            out_qx.as_mut_ptr(),
            out_qx.len(),
            out_qy.as_mut_ptr(),
            out_qy.len(),
            out_qz.as_mut_ptr(),
            out_qz.len(),
        );
    }
    for ch in 0..8 {
        let mut cbf = [0.0_f32; 5];
        let mut cbu = [0_u32; 2];
        let mut caf = [0.0_f32; 20];
        let mut cai = [0_i32; 11];
        for k in 0..5 {
            cbf[k] = bf[k][ch];
        }
        for k in 0..2 {
            cbu[k] = bu[k][ch];
        }
        for k in 0..20 {
            caf[k] = af[k][ch];
        }
        for k in 0..11 {
            cai[k] = ai[k][ch];
        }
        unpack_bias(&mut channels[ch].bias, &cbf, &cbu);
        unpack_ahrs(&mut channels[ch].ahrs, &caf, &cai);
    }
}
