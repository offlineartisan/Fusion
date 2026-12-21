use fusion_ahrs::{
    FUSION_MATRIX_IDENTITY, FUSION_VECTOR_ONES, FUSION_VECTOR_ZERO, FusionConvention,
    FusionPipeline, FusionPipelineBank8, FusionRemapAlignment, FusionVector, fusion_model_inertial,
    fusion_model_magnetic, fusion_remap, gedk_runtime_probe,
};
use std::fs;
use std::path::PathBuf;

const SUITES: &[(&str, usize)] = &[
    ("sensor_data", 13514),
    ("silence", 1024),
    ("overrange_impulse", 1024),
    ("mag_rejection", 2048),
    ("long_horizon", 50000),
];

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle")
}

fn read_f32_rows<const N: usize>(path: &PathBuf) -> Vec<[f32; N]> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    assert_eq!(bytes.len() % (N * 4), 0);
    let rows = bytes.len() / (N * 4);
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut row = [0.0_f32; N];
        for c in 0..N {
            let off = (r * N + c) * 4;
            row[c] =
                f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        }
        out.push(row);
    }
    out
}

fn is_transcendental_col(c: usize) -> bool {
    matches!(c, 7 | 8 | 9 | 16 | 17 | 20)
}

#[test]
fn oracle_parity_all_five_suites() {
    let dir = oracle_dir();
    for &(name, expected_frames) in SUITES {
        let inputs = read_f32_rows::<10>(&dir.join("inputs").join(format!("{name}.f32.bin")));
        let golden = read_f32_rows::<27>(&dir.join("golden").join(format!("{name}.f32.bin")));
        assert_eq!(inputs.len(), expected_frames, "input frames for {name}");
        assert_eq!(golden.len(), expected_frames, "golden frames for {name}");

        let mut pipe = FusionPipeline::new_oracle_default();
        let mut out = vec![[0.0_f32; 27]; expected_frames];
        pipe.process_block(&inputs, &mut out);

        let mut max_alg_ulp: u32 = 0;
        let mut max_alg_abs: f32 = 0.0;
        let mut max_trig_abs: f32 = 0.0;
        let mut nan_count = 0usize;
        let mut inf_count = 0usize;
        let mut first_alg_mismatch: Option<(usize, usize, f32, f32)> = None;

        for f in 0..expected_frames {
            for c in 0..27 {
                let a = out[f][c];
                let b = golden[f][c];
                if a.is_nan() {
                    nan_count += 1;
                }
                if a.is_infinite() {
                    inf_count += 1;
                }
                let diff = (a - b).abs();
                if is_transcendental_col(c) {
                    if diff > max_trig_abs {
                        max_trig_abs = diff;
                    }
                } else {
                    if diff > max_alg_abs {
                        max_alg_abs = diff;
                    }
                    let ua = a.to_bits();
                    let ub = b.to_bits();
                    let ulp = if a == 0.0 && b == 0.0 {
                        0
                    } else if (ua >> 31) == (ub >> 31) {
                        ua.abs_diff(ub)
                    } else {
                        u32::MAX
                    };
                    if ulp > max_alg_ulp {
                        max_alg_ulp = ulp;
                        if first_alg_mismatch.is_none() {
                            first_alg_mismatch = Some((f, c, a, b));
                        }
                    }
                }
            }
        }

        assert_eq!(nan_count, 0, "{name}: NaNs detected");
        assert_eq!(inf_count, 0, "{name}: Infs detected");
        assert!(
            max_alg_ulp <= 1 && max_alg_abs <= 1e-6,
            "{name}: algebraic drift max_ulp={max_alg_ulp}, max_abs={max_alg_abs:e}, first={first_alg_mismatch:?}"
        );
        assert!(
            max_trig_abs <= 1e-5,
            "{name}: trig drift max_abs={max_trig_abs:e}"
        );
        eprintln!(
            "SUITE {name:<18} frames={expected_frames:5} max_alg_ulp={max_alg_ulp} max_alg_abs={max_alg_abs:.3e} max_trig_abs={max_trig_abs:.3e}"
        );
    }
}

#[test]
fn bank8_matches_single_stream_bit_exact() {
    let dir = oracle_dir();
    let inputs = read_f32_rows::<10>(&dir.join("inputs/sensor_data.f32.bin"));
    let frames = 1024;
    let mut single = FusionPipeline::new_oracle_default();
    let mut single_out = vec![[0.0_f32; 13]; frames];
    single.process_core_block(&inputs[..frames], &mut single_out);

    let mut dt = vec![[0.0_f32; 8]; frames];
    let mut gx = vec![[0.0_f32; 8]; frames];
    let mut gy = vec![[0.0_f32; 8]; frames];
    let mut gz = vec![[0.0_f32; 8]; frames];
    let mut ax = vec![[0.0_f32; 8]; frames];
    let mut ay = vec![[0.0_f32; 8]; frames];
    let mut az = vec![[0.0_f32; 8]; frames];
    let mut mx = vec![[0.0_f32; 8]; frames];
    let mut my = vec![[0.0_f32; 8]; frames];
    let mut mz = vec![[0.0_f32; 8]; frames];
    for f in 0..frames {
        for ch in 0..8 {
            dt[f][ch] = inputs[f][0];
            gx[f][ch] = inputs[f][1];
            gy[f][ch] = inputs[f][2];
            gz[f][ch] = inputs[f][3];
            ax[f][ch] = inputs[f][4];
            ay[f][ch] = inputs[f][5];
            az[f][ch] = inputs[f][6];
            mx[f][ch] = inputs[f][7];
            my[f][ch] = inputs[f][8];
            mz[f][ch] = inputs[f][9];
        }
    }
    let mut qw = vec![[0.0_f32; 8]; frames];
    let mut qx = vec![[0.0_f32; 8]; frames];
    let mut qy = vec![[0.0_f32; 8]; frames];
    let mut qz = vec![[0.0_f32; 8]; frames];

    let mut bank = FusionPipelineBank8::new_oracle_default();
    bank.process_bank8_core(
        &dt, &gx, &gy, &gz, &ax, &ay, &az, &mx, &my, &mz, &mut qw, &mut qx, &mut qy, &mut qz,
    );

    for f in 0..frames {
        for ch in 0..8 {
            assert_eq!(qw[f][ch].to_bits(), single_out[f][3].to_bits());
            assert_eq!(qx[f][ch].to_bits(), single_out[f][4].to_bits());
            assert_eq!(qy[f][ch].to_bits(), single_out[f][5].to_bits());
            assert_eq!(qz[f][ch].to_bits(), single_out[f][6].to_bits());
        }
    }
}

#[test]
fn convention_remap_model_and_gedk_probe() {
    assert_eq!(FusionConvention::Nwu.to_str(), "North, West, Up (NWU)");
    assert_eq!(FusionConvention::Enu.to_str(), "East, North, Up (ENU)");
    assert_eq!(FusionConvention::Ned.to_str(), "North, East, Down (NED)");

    let v = FusionVector::new(1.0, 2.0, 3.0);
    assert_eq!(fusion_remap(v, FusionRemapAlignment::PXPYPZ), v);
    assert_eq!(
        fusion_remap(v, FusionRemapAlignment::NYPXPZ),
        FusionVector::new(-2.0, 1.0, 3.0)
    );
    assert_eq!(
        fusion_model_inertial(
            v,
            FUSION_MATRIX_IDENTITY,
            FUSION_VECTOR_ONES,
            FUSION_VECTOR_ZERO
        ),
        v
    );
    assert_eq!(
        fusion_model_magnetic(v, FUSION_MATRIX_IDENTITY, FUSION_VECTOR_ZERO),
        v
    );
    let sz = gedk_runtime_probe();
    assert_eq!(sz.width, gedk::Pixels(100.0));
    assert_eq!(sz.height, gedk::Pixels(27.0));
}
