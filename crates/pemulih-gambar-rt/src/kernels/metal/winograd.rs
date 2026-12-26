//! Shared Winograd F(2x2, 3x3) filter transforms for Metal kernels.
//!
//! Layout: `U[uv = 16, cout, cin]` row-major so each `(u, v)` slice is `[cout, cin]`,
//! matching OHWI with `transpose = true` for `simdgroup_load` and `mpp::tensor_ops::matmul2d`.

use half::f16;

use crate::error::{InferError, Result, narrow};

fn transform_kernel_3x3(read: impl Fn(usize, usize) -> f32) -> [f32; 16] {
    let mut t = [[0.0f32; 3]; 4];
    for x in 0..3 {
        let (g0, g1, g2) = (read(0, x), read(1, x), read(2, x));
        t[0][x] = g0;
        t[1][x] = 0.5 * (g0 + g1 + g2);
        t[2][x] = 0.5 * (g0 - g1 + g2);
        t[3][x] = g2;
    }
    let mut out = [0.0f32; 16];
    for (u, tr) in t.iter().enumerate() {
        let (t0, t1, t2) = (tr[0], tr[1], tr[2]);
        out[u * 4] = t0;
        out[u * 4 + 1] = 0.5 * (t0 + t1 + t2);
        out[u * 4 + 2] = 0.5 * (t0 - t1 + t2);
        out[u * 4 + 3] = t2;
    }
    out
}

/// Appends transformed FP16 Winograd filters (`[16, cout, cin]`) from OHWI FP16 weights.
/// Returns `None` if any transformed coefficient overflows finite FP16.
pub(in crate::kernels) fn append_ohwi_winograd_f16(
    src: &[u8],
    base: usize,
    cin: usize,
    cout: usize,
    out: &mut Vec<u8>,
) -> Result<Option<i32>> {
    let start = out.len().div_ceil(16) * 16;
    let slice_elems = cout * cin;
    out.resize(start + 16 * slice_elems * 2, 0);
    for co in 0..cout {
        for ci in 0..cin {
            let u_vals = transform_kernel_3x3(|ky, kx| {
                let idx = base + (((co * 3 + ky) * 3 + kx) * cin + ci) * 2;
                f16::from_le_bytes([src[idx], src[idx + 1]]).to_f32()
            });
            for (uv, &val) in u_vals.iter().enumerate() {
                let h = f16::from_f32(val);
                if val.is_finite() && h.is_infinite() {
                    out.truncate(start);
                    return Ok(None);
                }
                let dst = start + (uv * slice_elems + co * cin + ci) * 2;
                out[dst..dst + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
    }
    Ok(Some(narrow(start, "Metal Winograd FP16 weight offset")?))
}

/// Appends transformed FP32 Winograd filters (`[16, cout, cin]`) from OHWI FP32 weights.
pub(in crate::kernels) fn append_ohwi_winograd_f32(
    src: &[u8],
    base: usize,
    cin: usize,
    cout: usize,
    out: &mut Vec<u8>,
) -> Result<i32> {
    let start = out.len().div_ceil(16) * 16;
    let slice_elems = cout * cin;
    out.resize(start + 16 * slice_elems * 4, 0);
    for co in 0..cout {
        for ci in 0..cin {
            let u_vals = transform_kernel_3x3(|ky, kx| {
                let idx = base + (((co * 3 + ky) * 3 + kx) * cin + ci) * 4;
                f32::from_le_bytes([src[idx], src[idx + 1], src[idx + 2], src[idx + 3]])
            });
            for (uv, &val) in u_vals.iter().enumerate() {
                let dst = start + (uv * slice_elems + co * cin + ci) * 4;
                out[dst..dst + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
    }
    narrow(start, "Metal Winograd FP32 weight offset")
}

/// Guard helper for opt-in Metal 4 MPP TensorOps flag.
pub(in crate::kernels) fn parse_tensor_ops(options: &crate::session::SessionOptions) -> Result<bool> {
    match options.kernel_options.get("tensor_ops") {
        Some(&v) => crate::kernels::flag_option("Metal option", "tensor_ops", v),
        None => Ok(false),
    }
}

/// Ensures `context` actually has the Metal 4 MPP library when `tensor_ops` is enabled.
pub(in crate::kernels) fn check_tensor_ops(
    context: &pemulih_gambar_metal::MetalContext,
    use_tensor_ops: bool,
) -> Result<()> {
    if use_tensor_ops && !context.supports_tensor_ops() {
        return Err(InferError::InvalidArgument(format!(
            "Metal 4 MPP TensorOps requested on '{}', but Metal4={}/library unavailable",
            context.info.device_name, context.info.supports_metal4
        )));
    }
    Ok(())
}
