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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_images_decompress() {
        let families = [
            kernel_images(ModelFamily::GateRV3),
            kernel_images(ModelFamily::FDAT),
            tiling_images(),
        ];
        for (cubins, ptxs) in families {
            for cubin in cubins {
                assert!(cubin.decompress().unwrap().starts_with(b"\x7fELF"));
            }
            // PGRT_SKIP_NVRTC builds embed empty PTX stubs.
            for ptx in ptxs.iter().filter(|p| !p.data.is_empty()) {
                assert_eq!(ptx.decompress().unwrap().last(), Some(&0));
            }
        }
    }
}
