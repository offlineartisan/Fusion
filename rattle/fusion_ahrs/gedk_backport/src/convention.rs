//! Earth axes convention matching `FusionConvention.{h,c}`.

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FusionConvention {
    #[default]
    Nwu = 0,
    Enu = 1,
    Ned = 2,
}

impl FusionConvention {
    pub const fn to_str(self) -> &'static str {
        match self {
            Self::Nwu => "North, West, Up (NWU)",
            Self::Enu => "East, North, Up (ENU)",
            Self::Ned => "North, East, Down (NED)",
        }
    }

    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}
