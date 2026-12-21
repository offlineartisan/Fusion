//! Sensor axes remapping matching `FusionRemap.{h,c}`.

use crate::math::FusionVector;

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FusionRemapAlignment {
    #[default]
    PXPYPZ,
    PXPZNY,
    PXNZPY,
    PXNYNZ,
    PYPXNZ,
    PYPZPX,
    PYNZNX,
    PYNXPZ,
    PZPXPY,
    PZPYNX,
    PZNYPX,
    PZNXNY,
    NZPXNY,
    NZPYPX,
    NZNYNX,
    NZNXPY,
    NYPXPZ,
    NYPZNX,
    NYNZPX,
    NYNXNZ,
    NXPYNZ,
    NXPZPY,
    NXNZNY,
    NXNYPZ,
}

impl FusionRemapAlignment {
    pub const fn to_str(self) -> &'static str {
        match self {
            Self::PXPYPZ => "+X+Y+Z",
            Self::PXPZNY => "+X+Z-Y",
            Self::PXNZPY => "+X-Z+Y",
            Self::PXNYNZ => "+X-Y-Z",
            Self::PYPXNZ => "+Y+X-Z",
            Self::PYPZPX => "+Y+Z+X",
            Self::PYNZNX => "+Y-Z-X",
            Self::PYNXPZ => "+Y-X+Z",
            Self::PZPXPY => "+Z+X+Y",
            Self::PZPYNX => "+Z+Y-X",
            Self::PZNYPX => "+Z-Y+X",
            Self::PZNXNY => "+Z-X-Y",
            Self::NZPXNY => "-Z+X-Y",
            Self::NZPYPX => "-Z+Y+X",
            Self::NZNYNX => "-Z-Y-X",
            Self::NZNXPY => "-Z-X+Y",
            Self::NYPXPZ => "-Y+X+Z",
            Self::NYPZNX => "-Y+Z-X",
            Self::NYNZPX => "-Y-Z+X",
            Self::NYNXNZ => "-Y-X-Z",
            Self::NXPYNZ => "-X+Y-Z",
            Self::NXPZPY => "-X+Z+Y",
            Self::NXNZNY => "-X-Z-Y",
            Self::NXNYPZ => "-X-Y+Z",
        }
    }
}

#[inline]
pub fn fusion_remap(sensor: FusionVector, alignment: FusionRemapAlignment) -> FusionVector {
    match alignment {
        FusionRemapAlignment::PXPYPZ => sensor,
        FusionRemapAlignment::PXPZNY => FusionVector::new(sensor.x, sensor.z, -sensor.y),
        FusionRemapAlignment::PXNZPY => FusionVector::new(sensor.x, -sensor.z, sensor.y),
        FusionRemapAlignment::PXNYNZ => FusionVector::new(sensor.x, -sensor.y, -sensor.z),
        FusionRemapAlignment::PYPXNZ => FusionVector::new(sensor.y, sensor.x, -sensor.z),
        FusionRemapAlignment::PYPZPX => FusionVector::new(sensor.y, sensor.z, sensor.x),
        FusionRemapAlignment::PYNZNX => FusionVector::new(sensor.y, -sensor.z, -sensor.x),
        FusionRemapAlignment::PYNXPZ => FusionVector::new(sensor.y, -sensor.x, sensor.z),
        FusionRemapAlignment::PZPXPY => FusionVector::new(sensor.z, sensor.x, sensor.y),
        FusionRemapAlignment::PZPYNX => FusionVector::new(sensor.z, sensor.y, -sensor.x),
        FusionRemapAlignment::PZNYPX => FusionVector::new(sensor.z, -sensor.y, sensor.x),
        FusionRemapAlignment::PZNXNY => FusionVector::new(sensor.z, -sensor.x, -sensor.y),
        FusionRemapAlignment::NZPXNY => FusionVector::new(-sensor.z, sensor.x, -sensor.y),
        FusionRemapAlignment::NZPYPX => FusionVector::new(-sensor.z, sensor.y, sensor.x),
        FusionRemapAlignment::NZNYNX => FusionVector::new(-sensor.z, -sensor.y, -sensor.x),
        FusionRemapAlignment::NZNXPY => FusionVector::new(-sensor.z, -sensor.x, sensor.y),
        FusionRemapAlignment::NYPXPZ => FusionVector::new(-sensor.y, sensor.x, sensor.z),
        FusionRemapAlignment::NYPZNX => FusionVector::new(-sensor.y, sensor.z, -sensor.x),
        FusionRemapAlignment::NYNZPX => FusionVector::new(-sensor.y, -sensor.z, sensor.x),
        FusionRemapAlignment::NYNXNZ => FusionVector::new(-sensor.y, -sensor.x, -sensor.z),
        FusionRemapAlignment::NXPYNZ => FusionVector::new(-sensor.x, sensor.y, -sensor.z),
        FusionRemapAlignment::NXPZPY => FusionVector::new(-sensor.x, sensor.z, sensor.y),
        FusionRemapAlignment::NXNZNY => FusionVector::new(-sensor.x, -sensor.z, -sensor.y),
        FusionRemapAlignment::NXNYPZ => FusionVector::new(-sensor.x, -sensor.y, sensor.z),
    }
}
