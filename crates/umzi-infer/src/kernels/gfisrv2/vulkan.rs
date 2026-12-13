use super::*;
use crate::kernels::vulkan::*;

pub(in crate::kernels) fn model(package: &ModelPackage) -> Result<Model> {
    let net = network::Network::host();
    validate(package, &CONFIGURATION, net.bytes)?;

    Ok(Model {
        shader: umzi_vulkan::shaders::GFISRV2_BASELINE,
        info: umzi_common::ModelInfo {
            kernel: "gfisrv2",
            scale: 4,
            context: 0,
        },
        constraints: umzi_common::TilingConstraints {
            alignment: 1,
            minimum: 1,
            internal_border: 0,
            fixed_spatial_through: 0,
        },
        forward: Box::new(move |g, input| {
            let conv = |g: &mut Graph, x, c, f: network::Filter| {
                g.conv(x, c, [3, 3], f.weight, f.bias, FilterLayout::Oihw)
            };
            let norm = |g: &mut Graph, x, n: network::Norm| {
                g.map(
                    Op::RmsNorm,
                    &[x],
                    &[(n.scale / 4) as i32, (n.offset / 4) as i32],
                )
            };
            let init = conv(g, input, 48, net.first);
            let mut state = init;
            for (i, b) in net.body.iter().enumerate() {
                let x = norm(g, state, b.norm);
                let exp = conv(g, x, 256, b.expand);
                let mut branches = None;
                let mut offset = 208;
                for slot in 0..4 {
                    let kind = (slot + i) % 4;
                    let c = if kind == 0 { 30 } else { 6 };
                    let part = g.op(Op::Slice, &[exp], c, x.h, x.w, &[offset]);
                    offset += c;
                    let value = if kind == 0 {
                        let freq = g.spectrum(part);
                        let freq = norm(g, freq, b.fft.pre);
                        let pos = b.fft.position;
                        let z = g.conv(
                            freq,
                            60,
                            [3, 3],
                            pos.weight,
                            pos.bias,
                            FilterLayout::Depthwise,
                        );
                        let z = g.add(freq, z);
                        let proj = b.fft.project;
                        let z = g.conv(z, 60, [1, 1], proj.weight, proj.bias, FilterLayout::Oihw);
                        let z = g.inverse(z, x.w);
                        norm(g, z, b.fft.post)
                    } else {
                        let f = b.bands[kind - 1];
                        g.conv(
                            part,
                            6,
                            [[3, 3], [1, 11], [11, 1]][kind - 1],
                            f.weight,
                            f.bias,
                            FilterLayout::Depthwise,
                        )
                    };
                    branches = Some(if let Some(prev) = branches {
                        g.concat(prev, value)
                    } else {
                        value
                    });
                }
                let gate = g.op(
                    Op::SiluGate,
                    &[exp, branches.unwrap()],
                    128,
                    x.h,
                    x.w,
                    &[48],
                );
                let z = conv(g, gate, 48, b.project);
                let z = g.map(Op::Silu, &[z], &[]);
                state = g.map(Op::ScaledResidual, &[z, state], &[(b.gamma / 4) as i32]);
            }
            let z = conv(g, state, 96, net.tail_expand);
            let z = g.map(Op::Silu, &[z], &[]);
            let z = conv(g, z, 48, net.tail_project);
            let z = g.add(z, init);
            let z = conv(g, z, 48, net.last);
            g.shuffle(z, 4, 3)
        }),
    })
}
