use crate::{CommonError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ModelFamily {
    GateRV3 = 1,
    GFISRv2 = 2,
    GateRV2 = 3,
    MoESR = 4,
    SMoSR = 5,
    FiGSR = 6,
    MoSR = 7,
    ESRGAN = 8,
    DAT2 = 9,
    SPAN = 10,
    FDAT = 11,
}

impl ModelFamily {
    pub const ALL: [Self; 11] = [
        Self::GateRV3,
        Self::GFISRv2,
        Self::GateRV2,
        Self::MoESR,
        Self::SMoSR,
        Self::FiGSR,
        Self::MoSR,
        Self::ESRGAN,
        Self::DAT2,
        Self::SPAN,
        Self::FDAT,
    ];

    pub fn from_id(id: u32) -> Result<Self> {
        match id {
            1 => Ok(Self::GateRV3),
            2 => Ok(Self::GFISRv2),
            3 => Ok(Self::GateRV2),
            4 => Ok(Self::MoESR),
            5 => Ok(Self::SMoSR),
            6 => Ok(Self::FiGSR),
            7 => Ok(Self::MoSR),
            8 => Ok(Self::ESRGAN),
            9 => Ok(Self::DAT2),
            10 => Ok(Self::SPAN),
            11 => Ok(Self::FDAT),
            _ => Err(CommonError::InvalidFormat(format!(
                "pemulih-gambar kernel family is unavailable: {id}"
            ))),
        }
    }

    pub const fn id(self) -> u32 {
        self as u32
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::GateRV3 => "gaterv3",
            Self::GFISRv2 => "gfisrv2",
            Self::GateRV2 => "gaterv2",
            Self::MoESR => "moesr",
            Self::SMoSR => "smosr",
            Self::FiGSR => "figsr",
            Self::MoSR => "mosr",
            Self::ESRGAN => "esrgan",
            Self::DAT2 => "dat2",
            Self::SPAN => "span",
            Self::FDAT => "fdat",
        }
    }

    pub const fn expected_schema(self) -> u32 {
        match self {
            // GateRV3 2: section 3 holds FP32 weights at twice the schedule's FP16 offsets.
            // MoESR 2: dense convolution weights are stored as FP32 instead of FP16.
            Self::SMoSR | Self::GateRV3 | Self::MoESR => 2,
            _ => 1,
        }
    }

    pub const fn requires_cufft(self) -> bool {
        matches!(self, Self::GFISRv2 | Self::FiGSR)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum Precision {
    #[default]
    Mixed = 0,
    Fp16 = 1,
    Fp32 = 2,
}

impl Precision {
    pub fn from_u32(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::Mixed),
            1 => Ok(Self::Fp16),
            2 => Ok(Self::Fp32),
            _ => Err(CommonError::InvalidInput(format!(
                "Unsupported precision code: {value}"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Dtype {
    Float32 = 1,
    Float16 = 2,
}

impl Dtype {
    pub const fn element_bytes(self) -> usize {
        match self {
            Self::Float32 => 4,
            Self::Float16 => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Shape {
    pub dimensions: [u32; 4],
    pub rank: u32,
}

impl Shape {
    pub fn from_dims(dims: &[u32]) -> Result<Self> {
        let rank = u32::try_from(dims.len())
            .ok()
            .filter(|rank| (1..=4).contains(rank) && !dims.contains(&0));
        let Some(rank) = rank else {
            return Err(CommonError::InvalidInput(
                "Expected between 1 and 4 positive dimensions".into(),
            ));
        };
        let mut dimensions = [0u32; 4];
        dimensions[..dims.len()].copy_from_slice(dims);
        Ok(Self { dimensions, rank })
    }

    pub const fn nchw(n: u32, c: u32, h: u32, w: u32) -> Self {
        Self {
            dimensions: [n, c, h, w],
            rank: 4,
        }
    }

    pub fn as_slice(&self) -> &[u32] {
        &self.dimensions[..self.rank as usize]
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDesc {
    pub name: &'static str,
    pub shape: Shape,
    pub dtype: Dtype,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoDesc {
    pub input: TensorDesc,
    pub output: TensorDesc,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub kernel: &'static str,
    pub scale: u32,
    pub context: u32,
}
