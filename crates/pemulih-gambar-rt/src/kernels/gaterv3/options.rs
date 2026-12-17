//! GateRV3 kernel-option names and the feature switches they select.

pub(super) const DEFAULT_WORKSPACE_BYTES: usize = 64 * 1024 * 1024;

/// Session-wide feature switches. They are not part of the plan-cache key; the key
/// is built from the per-runner copies of `fp16`, `tune_projections` and `fp16_qkv`.
#[derive(Clone, Copy, Default)]
pub(super) struct GateFeatures {
    pub(super) graph: bool,
    pub(super) fp16: bool,
    /// FP32 activations, weights and convolutions (`fp32.rs`), without the FP16 fusions.
    pub(super) fp32: bool,
    pub(super) fuse_silu: bool,
    pub(super) tune_projections: bool,
    pub(super) fuse_gate_pool: bool,
    pub(super) fp16_qkv: bool,
    /// Full-FP16 only: use FP16 accumulation in the fused 32-channel 3x3 convolutions.
    pub(super) fp16_conv_accum: bool,
}

impl GateFeatures {
    /// The switch controlled by the user-facing kernel option `name`.
    pub(super) fn option_mut(&mut self, name: &str) -> Option<&mut bool> {
        match name {
            "fuse_silu" => Some(&mut self.fuse_silu),
            "tune_projections" => Some(&mut self.tune_projections),
            "fuse_gate_pool" => Some(&mut self.fuse_gate_pool),
            "fp16_qkv" => Some(&mut self.fp16_qkv),
            "fp16_conv_accum" => Some(&mut self.fp16_conv_accum),
            _ => None,
        }
    }
}
