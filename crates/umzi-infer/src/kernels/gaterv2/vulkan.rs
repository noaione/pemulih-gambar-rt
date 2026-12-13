use super::*;
use crate::kernels::vulkan::*;

pub(in crate::kernels) fn model(package: &ModelPackage) -> Result<Model> {
    let arch = network::parse_architecture(package.section(1))?;
    let net = network::Network::build(arch);
    let offsets = parameter_offsets(package, &net)?;

    Ok(Model {
        shader: umzi_vulkan::shaders::GATERV2_BASELINE,
        info: umzi_common::ModelInfo {
            kernel: "gaterv2",
            scale: 1,
            context: 0,
        },
        constraints: umzi_common::TilingConstraints {
            alignment: arch.alignment,
            minimum: arch.alignment / 2 + 1,
            internal_border: 0,
            fixed_spatial_through: 0,
        },
        forward: Box::new(move |g, input| {
            let ptr = |idx: usize| (offsets[idx] / 4) as i32;
            let linear = |g: &mut Graph, x, c, w: usize, b: usize| {
                g.conv(x, c, [1; 2], offsets[w], offsets[b], FilterLayout::Oihw)
            };
            let rms = |g: &mut Graph, x, w, b| g.map(Op::RmsNorm, &[x], &[ptr(w), ptr(b)]);
            let blocks = |g: &mut Graph, mut x: Tensor, level: &network::Level| {
                let c = x.c;
                for m in &level.blocks {
                    let z = rms(g, x, m.norm_scale, m.norm_offset);
                    let z = linear(g, z, 2 * c, m.expand_w, m.expand_b);
                    let z = g.conv(
                        z,
                        2 * c,
                        [3; 2],
                        offsets[m.local_w],
                        offsets[m.local_b],
                        FilterLayout::ChannelPairs,
                    );
                    let z = g.op(Op::MultiplyHalves, &[z], c, x.h, x.w, &[]);
                    let mean = g.op(Op::Mean, &[z], c, 1, 1, &[]);
                    let sca = linear(g, mean, c, m.sca_w, m.sca_b);
                    x = g.map(Op::PoolResidual, &[z, sca, x], &[ptr(m.gamma0)]);
                    let z = rms(g, x, m.glob_scale, m.glob_offset);
                    let exp = linear(g, z, 3 * c, m.fc1_w, m.fc1_b);
                    let mut parts = vec![exp];
                    for (i, (w, b, k)) in [
                        (m.square_w, m.square_b, [3, 3]),
                        (m.row_w, m.row_b, [1, 11]),
                        (m.column_w, m.column_b, [11, 1]),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let z = g.op(
                            Op::Slice,
                            &[exp],
                            c / 8,
                            x.h,
                            x.w,
                            &[3 * c - (3 - i as i32) * (c / 8)],
                        );
                        parts.push(g.conv(
                            z,
                            c / 8,
                            k,
                            offsets[w],
                            offsets[b],
                            FilterLayout::Depthwise,
                        ));
                    }
                    let gate = g.op(Op::MishInception, &parts, 3 * c / 2, x.h, x.w, &[c / 8]);
                    let z = linear(g, gate, c, m.fc2_w, m.fc2_b);
                    x = g.map(Op::MishScaledResidual, &[z, x], &[ptr(m.gamma1)]);
                }
                x
            };
            let align = |v| (v + arch.alignment - 1) / arch.alignment * arch.alignment;
            let pad = g.op(
                Op::ReflectPad,
                &[input],
                3,
                align(input.h),
                align(input.w),
                &[],
            );
            let mut x = g.conv(
                pad,
                arch.base,
                [3; 2],
                offsets[net.in_w],
                offsets[net.in_b],
                FilterLayout::Oihw,
            );
            let mut skips = vec![];
            for level in &net.encoder {
                x = blocks(g, x, level);
                skips.push(x);
                let z = g.conv(
                    x,
                    x.c / 2,
                    [3; 2],
                    offsets[level.scale_w],
                    0,
                    FilterLayout::NoBias,
                );
                x = g.op(Op::Unshuffle, &[z], 2 * x.c, x.h / 2, x.w / 2, &[]);
            }
            let c = x.c;
            let k = arch.keys();
            for b in &net.latent {
                let norm = rms(g, x, b.scale, b.offset);
                let exp = linear(g, norm, 3 * c, b.fc1_w, b.fc1_b);
                let v = g.op(Op::Slice, &[exp], c, x.h, x.w, &[2 * c]);
                let qkv = linear(g, v, 2 * k + c, b.qkv_w, b.qkv_b);
                let qk = g.op(Op::NormalizeQk, &[qkv], 2 * k, x.h, x.w, &[k]);
                let matrix = g.op(
                    Op::AttentionMatrix,
                    &[qk, qkv],
                    k + 1,
                    1,
                    c + 1,
                    &[k, c, arch.eps.to_bits() as i32],
                );
                let attention = g.op(Op::Attention, &[qk, matrix], c, x.h, x.w, &[k]);
                let gate = g.op(Op::MishGate, &[exp, attention], 3 * c / 2, x.h, x.w, &[c]);
                let z = linear(g, gate, c, b.fc2_w, b.fc2_b);
                x = g.map(Op::Mish, &[z], &[]);
            }
            for (level, skip) in net.decoder.iter().zip(skips.into_iter().rev()) {
                let up = g.conv(
                    x,
                    2 * x.c,
                    [3; 2],
                    offsets[level.scale_w],
                    0,
                    FilterLayout::NoBias,
                );
                let up = g.shuffle(up, 2, skip.c);
                let cat = g.concat(up, skip);
                x = linear(g, cat, skip.c, level.shor_w, level.shor_b);
                x = blocks(g, x, level);
            }
            let out = g.conv(
                x,
                3,
                [3; 2],
                offsets[net.out_w],
                offsets[net.out_b],
                FilterLayout::Oihw,
            );
            let out = g.op(Op::Crop, &[out], 3, input.h, input.w, &[]);
            g.add(out, input)
        }),
    })
}
