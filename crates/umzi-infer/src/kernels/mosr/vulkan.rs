use super::*;
use crate::kernels::vulkan::*;

pub(in crate::kernels) fn model(package: &ModelPackage) -> Result<Model> {
    let arch = network::parse_architecture(package.section(1))?;
    let net = network::Network::build(arch, false, false, false);
    if !package.section(2).is_empty()
        || package.section(3).len() != net.bytes
        || package.section(4).len() != 32
    {
        return Err(InferError::InvalidArgument("Invalid MoSR package".into()));
    }

    Ok(Model {
        shader: umzi_vulkan::shaders::MOSR_BASELINE,
        info: umzi_common::ModelInfo {
            kernel: "mosr",
            scale: arch.scale_u32(),
            context: 0,
        },
        constraints: umzi_common::TilingConstraints {
            alignment: 1,
            minimum: 1,
            internal_border: 0,
            fixed_spatial_through: 0,
        },
        forward: Box::new(move |g, input| {
            let conv = |g: &mut Graph, x, f: network::Filter| {
                g.conv(
                    x,
                    f.cout as i32,
                    [f.k as i32; 2],
                    f.weight,
                    f.bias,
                    FilterLayout::Oihw,
                )
            };
            let act = |g: &mut Graph, x, f| {
                let y = conv(g, x, f);
                g.map(Op::Mish, &[y], &[])
            };
            let mut x = conv(g, input, net.stem);
            for b in &net.blocks {
                let norm = g.map(
                    Op::LayerNorm,
                    &[x],
                    &[(b.norm_weight / 4) as i32, (b.norm_bias / 4) as i32],
                );
                let fc = conv(g, norm, b.fc1);
                let z = g.op(
                    Op::Slice,
                    &[fc],
                    arch.dim,
                    x.h,
                    x.w,
                    &[2 * arch.hidden - arch.dim],
                );
                let dw = g.conv(
                    z,
                    arch.dim,
                    [arch.kernel_size; 2],
                    b.dw.weight,
                    b.dw.bias,
                    FilterLayout::Depthwise,
                );
                let gate = g.op(Op::MishGate, &[fc, dw], arch.hidden, x.h, x.w, &[arch.dim]);
                let update = act(g, gate, b.fc2);
                x = g.map(Op::ShiftedAdd, &[x, update], &[]);
            }
            x = act(g, x, net.tail0);
            x = act(g, x, net.tail1);
            x = conv(g, x, net.tail2);
            let sc = act(g, input, net.sc0);
            let sc = act(g, sc, net.sc1);
            let short = conv(g, input, net.sc11);
            let sc = g.add(sc, short);
            x = g.map(Op::ShiftedAdd, &[x, sc], &[]);
            let s = arch.scale;
            if net.dys_offset.cout > 0 {
                let off = conv(g, x, net.dys_offset);
                let scope = g.conv(
                    x,
                    off.c,
                    [1; 2],
                    net.dys_scope.weight,
                    0,
                    FilterLayout::NoBias,
                );
                let up = g.op(
                    Op::DySample,
                    &[x, off, scope],
                    x.c,
                    x.h * s,
                    x.w * s,
                    &[s, arch.dysample_groups],
                );
                conv(g, up, net.dys_end)
            } else {
                let up = conv(g, x, net.upsample_conv);
                g.op(
                    Op::EnsembleShuffle,
                    &[up],
                    3,
                    x.h * s,
                    x.w * s,
                    &[s, up.c / (3 * s * s)],
                )
            }
        }),
    })
}
