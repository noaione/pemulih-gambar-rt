//! Weight packing, FP16 conversion, and device upload.

use pemulih_gambar_cuda::sys::cuda::CUdeviceptr;
use pemulih_gambar_cuda::{DeviceBuffer, float_to_half};

use super::Gaterv2Session;
use super::network::{Level, Meta, Network};
use crate::error::{InferError, Result, narrow};

const MISSING: u64 = u64::MAX;

impl Gaterv2Session {
    fn parameter_use(net: &Network) -> Vec<u8> {
        let mut use_mask = vec![0u8; net.counts.len()];
        let fp32 = |mask: &mut [u8], items: &[usize]| {
            for &i in items {
                mask[i] |= 1;
            }
        };
        let fp16 = |mask: &mut [u8], items: &[usize]| {
            for &i in items {
                mask[i] |= 2;
            }
        };
        fp32(&mut use_mask, &[net.in_w, net.in_b, net.out_w, net.out_b]);
        let mark_meta = |mask: &mut [u8], m: &Meta| {
            fp32(
                mask,
                &[
                    m.norm_scale,
                    m.norm_offset,
                    m.local_w,
                    m.local_b,
                    m.sca_w,
                    m.sca_b,
                    m.gamma0,
                    m.glob_scale,
                    m.glob_offset,
                    m.square_w,
                    m.square_b,
                    m.row_w,
                    m.row_b,
                    m.column_w,
                    m.column_b,
                    m.gamma1,
                ],
            );
            fp16(
                mask,
                &[m.expand_w, m.expand_b, m.fc1_w, m.fc1_b, m.fc2_w, m.fc2_b],
            );
        };
        for level in &net.encoder {
            for m in &level.blocks {
                mark_meta(&mut use_mask, m);
            }
            fp16(&mut use_mask, &[level.scale_w]);
        }
        for block in &net.latent {
            fp32(&mut use_mask, &[block.scale, block.offset, block.qkv_b]);
            fp16(
                &mut use_mask,
                &[
                    block.fc1_w,
                    block.fc1_b,
                    block.qkv_w,
                    block.fc2_w,
                    block.fc2_b,
                ],
            );
        }
        for level in &net.decoder {
            fp16(&mut use_mask, &[level.scale_w, level.shor_w, level.shor_b]);
            for m in &level.blocks {
                mark_meta(&mut use_mask, m);
            }
        }
        use_mask
    }

    pub(super) fn upload_weights(
        ctx: pemulih_gambar_cuda::sys::cuda::CUcontext,
        dev: i32,
        net: &Network,
        data: &[u8],
        package_offsets: &[usize],
        fp32: bool,
    ) -> Result<UploadedWeights> {
        let mut values = vec![0f32; data.len() / 4];
        for (value, chunk) in values.iter_mut().zip(data.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*chunk);
        }

        let to_krsc = |values: &mut [f32],
                       index: usize,
                       outputs: usize,
                       inputs: usize,
                       row_fn: &dyn Fn(usize) -> usize| {
            let base = package_offsets[index] / 4;
            let original = values[base..base + outputs * inputs * 9].to_vec();
            for o in 0..outputs {
                let dst_o = row_fn(o);
                for i in 0..inputs {
                    for t in 0..9 {
                        values[base + (dst_o * 9 + t) * inputs + i] =
                            original[(o * inputs + i) * 9 + t];
                    }
                }
            }
        };

        let pack_local_weights = |values: &mut [f32], level: &Level| {
            let channels = level.dim as usize;
            for meta in &level.blocks {
                let base = package_offsets[meta.local_w] / 4;
                let original = values[base..base + 2 * channels * 18].to_vec();
                for tap in 0..18 {
                    for pair in 0..(channels / 2) {
                        let packed = base + tap * 2 * channels + 4 * pair;
                        for side in 0..2 {
                            for output in 0..2 {
                                values[packed + 2 * side + output] =
                                    original[(side * channels + 2 * pair + output) * 18 + tap];
                            }
                        }
                    }
                }
            }
        };

        for level in &net.encoder {
            let dim = level.dim as usize;
            to_krsc(&mut values, level.scale_w, dim / 2, dim, &|o| o);
            pack_local_weights(&mut values, level);
        }
        for level in &net.decoder {
            let half = level.dim as usize;
            let dim = 2 * half;
            to_krsc(&mut values, level.scale_w, 2 * dim, dim, &|o| {
                (o % 4) * half + o / 4
            });
            pack_local_weights(&mut values, level);
        }

        // Only the QKV projection reads the last third of a latent fc1, so it takes that part in
        // for FP16/mixed. FP32 keeps the original matmul order for closer parity with Torch.
        let mut counts = net.counts.clone();
        if !fp32 {
            let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
            for block in &net.latent {
                let at = |index: usize| package_offsets[index] / 4;
                let dim = net.counts[block.scale] as usize;
                let rows = net.counts[block.qkv_b] as usize;
                let tail_w = values[at(block.fc1_w) + 2 * dim * dim..][..dim * dim].to_vec();
                let tail_b = values[at(block.fc1_b) + 2 * dim..][..dim].to_vec();
                for r in 0..rows {
                    let row = &values[at(block.qkv_w) + r * dim..][..dim];
                    let bias: f32 = row.iter().zip(&tail_b).map(|(q, b)| q * b).sum();
                    values[at(block.qkv_b) + r] += bias;
                }
                let qkv = &mut values[at(block.qkv_w)..][..rows * dim];
                std::thread::scope(|scope| {
                    for part in qkv.chunks_mut(rows.div_ceil(threads) * dim) {
                        scope.spawn(|| {
                            for row in part.chunks_exact_mut(dim) {
                                let mut folded = vec![0f32; dim];
                                for (&q, tail) in row.iter().zip(tail_w.chunks_exact(dim)) {
                                    for (sum, &w) in folded.iter_mut().zip(tail) {
                                        *sum += q * w;
                                    }
                                }
                                row.copy_from_slice(&folded);
                            }
                        });
                    }
                });
                counts[block.fc1_w] = (2 * dim * dim) as u64;
                counts[block.fc1_b] = 2 * dim as u64;
            }
        }

        let use_mask = if fp32 {
            vec![1u8; net.counts.len()]
        } else {
            Self::parameter_use(net)
        };
        let mut offsets32 = vec![MISSING; net.counts.len()];
        let mut offsets16 = vec![MISSING; net.counts.len()];
        let mut packed32: Vec<u8> = Vec::new();
        let mut packed16: Vec<u8> = Vec::new();
        for (i, &count) in counts.iter().enumerate() {
            let src_start = package_offsets[i] / 4;
            let count: usize = narrow(count, "GateRV2 parameter count")?;
            let src_slice = &values[src_start..src_start + count];

            if (use_mask[i] & 1) != 0 {
                let aligned_len = (packed32.len() + 255) & !255;
                packed32.resize(aligned_len, 0);
                offsets32[i] = packed32.len() as u64;
                for &v in src_slice {
                    packed32.extend_from_slice(&v.to_le_bytes());
                }
            }
            if (use_mask[i] & 2) != 0 {
                let aligned_len = (packed16.len() + 255) & !255;
                packed16.resize(aligned_len, 0);
                offsets16[i] = packed16.len() as u64;
                for &v in src_slice {
                    packed16.extend_from_slice(&float_to_half(v).to_le_bytes());
                }
            }
        }

        let w32_bytes = packed32.len();
        let w16_bytes = packed16.len();
        let dev32 = DeviceBuffer::alloc(ctx, dev, w32_bytes.max(256), "GateRV2 FP32 weights")?;
        dev32.upload(&packed32)?;
        let dev16 = if fp32 {
            DeviceBuffer::empty(ctx)
        } else {
            let buf = DeviceBuffer::alloc(ctx, dev, w16_bytes.max(256), "GateRV2 FP16 weights")?;
            buf.upload(&packed16)?;
            buf
        };
        Ok(UploadedWeights {
            weights32: dev32,
            weights16: dev16,
            offsets32,
            offsets16,
            weight32_bytes: w32_bytes,
            weight16_bytes: w16_bytes,
        })
    }

    pub(super) fn param(&self, index: usize) -> Result<CUdeviceptr> {
        let off = self.offsets32[index];
        if off == MISSING {
            return Err(InferError::InvalidArgument(
                "GateRV2 parameter has no FP32 copy".into(),
            ));
        }
        Ok(self.weights + off)
    }

    pub(super) fn filter(&self, index: usize) -> Result<CUdeviceptr> {
        let off = self.offsets16[index];
        if off == MISSING {
            return Err(InferError::InvalidArgument(
                "GateRV2 parameter has no FP16 copy".into(),
            ));
        }
        Ok(self.half_weights + off)
    }
}

/// FP32 and FP16 parameter buffers with each parameter's byte offset in them.
pub(super) struct UploadedWeights {
    pub(super) weights32: DeviceBuffer,
    pub(super) weights16: DeviceBuffer,
    pub(super) offsets32: Vec<u64>,
    pub(super) offsets16: Vec<u64>,
    pub(super) weight32_bytes: usize,
    pub(super) weight16_bytes: usize,
}
