use pemulih_gambar_common::ModelFamily;

use crate::context::KernelImage;

include!(concat!(env!("OUT_DIR"), "/embedded_kernels.rs"));

pub fn kernel_images(family: ModelFamily) -> (&'static [KernelImage], &'static [KernelImage]) {
    match family {
        ModelFamily::GateRV3 => (GATERV3_CUBINS, GATERV3_PTX),
        ModelFamily::GateRV2 => (GATERV2_CUBINS, GATERV2_PTX),
        ModelFamily::MoESR => (MOESR_CUBINS, MOESR_PTX),
        ModelFamily::GFISRv2 => (GFISRV2_CUBINS, GFISRV2_PTX),
        ModelFamily::SMoSR => (SMOSR_CUBINS, SMOSR_PTX),
        ModelFamily::FiGSR => (FIGSR_CUBINS, FIGSR_PTX),
        ModelFamily::MoSR => (MOSR_CUBINS, MOSR_PTX),
        ModelFamily::ESRGAN => (ESRGAN_CUBINS, ESRGAN_PTX),
        ModelFamily::DAT2 => (DAT2_CUBINS, DAT2_PTX),
        ModelFamily::SPAN => (SPAN_CUBINS, SPAN_PTX),
        ModelFamily::FDAT => (FDAT_CUBINS, FDAT_PTX),
    }
}

pub fn tiling_images() -> (&'static [KernelImage], &'static [KernelImage]) {
    (TILING_CUBINS, TILING_PTX)
}
