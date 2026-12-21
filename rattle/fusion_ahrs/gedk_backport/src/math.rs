//! Quaternion, vector, matrix, and Euler math matching `FusionMath.h`.

use std::f32::consts::PI;

/// 3D vector.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FusionVector {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

/// Quaternion `[w, x, y, z]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FusionQuaternion {
    pub w: f32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Default for FusionQuaternion {
    fn default() -> Self {
        FUSION_QUATERNION_IDENTITY
    }
}

/// 3x3 row-major matrix.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FusionMatrix {
    pub xx: f32,
    pub xy: f32,
    pub xz: f32,
    pub yx: f32,
    pub yy: f32,
    pub yz: f32,
    pub zx: f32,
    pub zy: f32,
    pub zz: f32,
}

impl Default for FusionMatrix {
    fn default() -> Self {
        FUSION_MATRIX_IDENTITY
    }
}

/// ZYX Euler angles in degrees.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FusionEuler {
    pub roll: f32,
    pub pitch: f32,
    pub yaw: f32,
}

pub const FUSION_VECTOR_ZERO: FusionVector = FusionVector {
    x: 0.0,
    y: 0.0,
    z: 0.0,
};

pub const FUSION_VECTOR_ONES: FusionVector = FusionVector {
    x: 1.0,
    y: 1.0,
    z: 1.0,
};

pub const FUSION_QUATERNION_IDENTITY: FusionQuaternion = FusionQuaternion {
    w: 1.0,
    x: 0.0,
    y: 0.0,
    z: 0.0,
};

pub const FUSION_MATRIX_IDENTITY: FusionMatrix = FusionMatrix {
    xx: 1.0,
    xy: 0.0,
    xz: 0.0,
    yx: 0.0,
    yy: 1.0,
    yz: 0.0,
    zx: 0.0,
    zy: 0.0,
    zz: 1.0,
};

pub const FUSION_EULER_ZERO: FusionEuler = FusionEuler {
    roll: 0.0,
    pitch: 0.0,
    yaw: 0.0,
};

impl FusionVector {
    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }

    #[inline]
    pub const fn from_array(a: [f32; 3]) -> Self {
        Self {
            x: a[0],
            y: a[1],
            z: a[2],
        }
    }
}

impl FusionQuaternion {
    #[inline]
    pub const fn new(w: f32, x: f32, y: f32, z: f32) -> Self {
        Self { w, x, y, z }
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 4] {
        [self.w, self.x, self.y, self.z]
    }

    #[inline]
    pub const fn from_array(a: [f32; 4]) -> Self {
        Self {
            w: a[0],
            x: a[1],
            y: a[2],
            z: a[3],
        }
    }
}

#[inline]
pub fn fusion_degrees_to_radians(degrees: f32) -> f32 {
    degrees * (PI / 180.0_f32)
}

#[inline]
pub fn fusion_radians_to_degrees(radians: f32) -> f32 {
    radians * (180.0_f32 / PI)
}

#[inline]
pub fn fusion_arc_sin(value: f32) -> f32 {
    if value <= -1.0_f32 {
        return PI / -2.0_f32;
    }
    if value >= 1.0_f32 {
        return PI / 2.0_f32;
    }
    value.asin()
}

/// Fast inverse square root matching `FusionMath.h` (magic `0x5F1F1412`, 1 Newton step).
#[inline]
pub fn fusion_fast_inverse_sqrt(x: f32) -> f32 {
    let i = x.to_bits() as i32;
    let y = f32::from_bits(0x5F1F_1412_i32.wrapping_sub(i >> 1) as u32);
    y * (1.69000231_f32 - (((0.714158168_f32 * x) * y) * y))
}

#[inline]
pub fn fusion_vector_is_zero(v: FusionVector) -> bool {
    (v.x == 0.0_f32) && (v.y == 0.0_f32) && (v.z == 0.0_f32)
}

#[inline]
pub fn fusion_vector_equal(a: FusionVector, b: FusionVector) -> bool {
    (a.x == b.x) && (a.y == b.y) && (a.z == b.z)
}

#[inline]
pub fn fusion_vector_add(a: FusionVector, b: FusionVector) -> FusionVector {
    FusionVector {
        x: a.x + b.x,
        y: a.y + b.y,
        z: a.z + b.z,
    }
}

#[inline]
pub fn fusion_vector_subtract(a: FusionVector, b: FusionVector) -> FusionVector {
    FusionVector {
        x: a.x - b.x,
        y: a.y - b.y,
        z: a.z - b.z,
    }
}

#[inline]
pub fn fusion_vector_scale(v: FusionVector, s: f32) -> FusionVector {
    FusionVector {
        x: v.x * s,
        y: v.y * s,
        z: v.z * s,
    }
}

#[inline]
pub fn fusion_vector_sum(v: FusionVector) -> f32 {
    (v.x + v.y) + v.z
}

#[inline]
pub fn fusion_vector_hadamard(a: FusionVector, b: FusionVector) -> FusionVector {
    FusionVector {
        x: a.x * b.x,
        y: a.y * b.y,
        z: a.z * b.z,
    }
}

#[inline]
pub fn fusion_vector_cross(a: FusionVector, b: FusionVector) -> FusionVector {
    FusionVector {
        x: a.y * b.z - a.z * b.y,
        y: a.z * b.x - a.x * b.z,
        z: a.x * b.y - a.y * b.x,
    }
}

#[inline]
pub fn fusion_vector_dot(a: FusionVector, b: FusionVector) -> f32 {
    fusion_vector_sum(fusion_vector_hadamard(a, b))
}

#[inline]
pub fn fusion_vector_norm_squared(v: FusionVector) -> f32 {
    fusion_vector_sum(fusion_vector_hadamard(v, v))
}

#[inline]
pub fn fusion_vector_norm(v: FusionVector) -> f32 {
    fusion_vector_norm_squared(v).sqrt()
}

#[inline]
pub fn fusion_vector_normalise(v: FusionVector) -> FusionVector {
    fusion_vector_scale(v, fusion_fast_inverse_sqrt(fusion_vector_norm_squared(v)))
}

#[inline]
pub fn fusion_quaternion_add(a: FusionQuaternion, b: FusionQuaternion) -> FusionQuaternion {
    FusionQuaternion {
        w: a.w + b.w,
        x: a.x + b.x,
        y: a.y + b.y,
        z: a.z + b.z,
    }
}

#[inline]
pub fn fusion_quaternion_scale(q: FusionQuaternion, s: f32) -> FusionQuaternion {
    FusionQuaternion {
        w: q.w * s,
        x: q.x * s,
        y: q.y * s,
        z: q.z * s,
    }
}

#[inline]
pub fn fusion_quaternion_sum(q: FusionQuaternion) -> f32 {
    ((q.w + q.x) + q.y) + q.z
}

#[inline]
pub fn fusion_quaternion_hadamard(a: FusionQuaternion, b: FusionQuaternion) -> FusionQuaternion {
    FusionQuaternion {
        w: a.w * b.w,
        x: a.x * b.x,
        y: a.y * b.y,
        z: a.z * b.z,
    }
}

#[inline]
pub fn fusion_quaternion_product(a: FusionQuaternion, b: FusionQuaternion) -> FusionQuaternion {
    FusionQuaternion {
        w: ((a.w * b.w - a.x * b.x) - a.y * b.y) - a.z * b.z,
        x: ((a.w * b.x + a.x * b.w) + a.y * b.z) - a.z * b.y,
        y: ((a.w * b.y - a.x * b.z) + a.y * b.w) + a.z * b.x,
        z: ((a.w * b.z + a.x * b.y) - a.y * b.x) + a.z * b.w,
    }
}

#[inline]
pub fn fusion_quaternion_vector_product(q: FusionQuaternion, v: FusionVector) -> FusionQuaternion {
    FusionQuaternion {
        w: ((-q.x * v.x) - q.y * v.y) - q.z * v.z,
        x: (q.w * v.x + q.y * v.z) - q.z * v.y,
        y: (q.w * v.y - q.x * v.z) + q.z * v.x,
        z: (q.w * v.z + q.x * v.y) - q.y * v.x,
    }
}

#[inline]
pub fn fusion_quaternion_norm_squared(q: FusionQuaternion) -> f32 {
    fusion_quaternion_sum(fusion_quaternion_hadamard(q, q))
}

#[inline]
pub fn fusion_quaternion_norm(q: FusionQuaternion) -> f32 {
    fusion_quaternion_norm_squared(q).sqrt()
}

#[inline]
pub fn fusion_quaternion_normalise(q: FusionQuaternion) -> FusionQuaternion {
    fusion_quaternion_scale(
        q,
        fusion_fast_inverse_sqrt(fusion_quaternion_norm_squared(q)),
    )
}

#[inline]
pub fn fusion_matrix_scale(m: FusionMatrix, s: f32) -> FusionMatrix {
    FusionMatrix {
        xx: m.xx * s,
        xy: m.xy * s,
        xz: m.xz * s,
        yx: m.yx * s,
        yy: m.yy * s,
        yz: m.yz * s,
        zx: m.zx * s,
        zy: m.zy * s,
        zz: m.zz * s,
    }
}

#[inline]
pub fn fusion_matrix_multiply(m: FusionMatrix, v: FusionVector) -> FusionVector {
    FusionVector {
        x: (m.xx * v.x + m.xy * v.y) + m.xz * v.z,
        y: (m.yx * v.x + m.yy * v.y) + m.yz * v.z,
        z: (m.zx * v.x + m.zy * v.y) + m.zz * v.z,
    }
}

#[inline]
pub fn fusion_quaternion_to_matrix(q: FusionQuaternion) -> FusionMatrix {
    let two_qw = 2.0_f32 * q.w;
    let two_qx = 2.0_f32 * q.x;
    let two_qy = 2.0_f32 * q.y;
    let two_qz = 2.0_f32 * q.z;
    FusionMatrix {
        xx: (two_qw * q.w - 1.0_f32) + two_qx * q.x,
        xy: two_qx * q.y - two_qw * q.z,
        xz: two_qx * q.z + two_qw * q.y,
        yx: two_qx * q.y + two_qw * q.z,
        yy: (two_qw * q.w - 1.0_f32) + two_qy * q.y,
        yz: two_qy * q.z - two_qw * q.x,
        zx: two_qx * q.z - two_qw * q.y,
        zy: two_qy * q.z + two_qw * q.x,
        zz: (two_qw * q.w - 1.0_f32) + two_qz * q.z,
    }
}

#[inline]
pub fn fusion_quaternion_to_euler(q: FusionQuaternion) -> FusionEuler {
    FusionEuler {
        roll: fusion_radians_to_degrees(
            (q.y * q.z + q.w * q.x).atan2((q.w * q.w + q.z * q.z) - 0.5_f32),
        ),
        pitch: fusion_radians_to_degrees(fusion_arc_sin(2.0_f32 * (q.w * q.y - q.x * q.z))),
        yaw: fusion_radians_to_degrees(
            (q.x * q.y + q.w * q.z).atan2((q.w * q.w + q.x * q.x) - 0.5_f32),
        ),
    }
}
