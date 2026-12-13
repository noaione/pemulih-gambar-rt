use super::*;
use crate::kernels::vulkan::*;

pub(in crate::kernels) fn model(package: &ModelPackage) -> Result<Model> {
    let net = network::Network::new(4);
    validate(package, &CONFIGURATION, net.bytes)?;

    Ok(Model {
        shader: umzi_vulkan::shaders::FIGSR_BASELINE,
        info: umzi_common::ModelInfo {
            kernel: "figsr",
            scale: 2,
            context: 0,
        },
        constraints: umzi_common::TilingConstraints {
            alignment: 2,
            minimum: 6,
            internal_border: 8,
            fixed_spatial_through: 0,
        },
        forward: Box::new(move |g, input| {
            let conv = |g: &mut Graph, x, f: network::Filter| {
                g.conv(
                    x,
                    f.cout,
                    [f.kh, f.kw],
                    f.weight,
                    f.bias,
                    if f.groups == 1 {
                        FilterLayout::Ohwi
                    } else {
                        FilterLayout::Depthwise
                    },
                )
            };
            let norm = |g: &mut Graph, x: Tensor, addr: usize| {
                g.map(
                    Op::RmsNorm,
                    &[x],
                    &[(addr / 4) as i32, (addr / 4) as i32 + x.c, 1],
                )
            };
            let rgb = g.map(Op::NormalizeRgb, &[input], &[(net.rgb / 4) as i32]);
            let pad = g.op(
                Op::ReflectPad,
                &[rgb],
                8,
                input.h + 8 + input.h % 2,
                input.w + 8 + input.w % 2,
                &[4],
            );
            let stem = conv(g, pad, net.head);
            let mut state = stem;
            let mut middle = stem;
            for (i, b) in net.blocks.iter().enumerate() {
                let x = norm(g, state, b.norm);
                let exp = conv(g, x, b.expand);
                let ft = g.op(Op::Slice, &[exp], 8, x.h, x.w, &[128]);
                let spec = g.spectrum(ft);
                let spec = norm(g, spec, b.spectral_norm);
                let pos = conv(g, spec, b.fpe);
                let spec = g.add(spec, pos);
                let spec = conv(g, spec, b.fdc);
                let inv = g.inverse(spec, x.w);
                let mut branches = norm(g, inv, b.inverse_norm);
                for f in [b.square, b.row, b.column] {
                    let branch = g.op(Op::Slice, &[exp], 8, x.h, x.w, &[128 + branches.c]);
                    let branch = conv(g, branch, f);
                    branches = g.concat(branches, branch);
                }
                let gate = g.op(Op::SiluGate, &[exp, branches], 80, x.h, x.w, &[32]);
                let update = conv(g, gate, b.project);
                state = g.add(state, update);
                if i + 1 == GROUP_BLOCKS as usize {
                    middle = state;
                }
            }
            let end = conv(g, state, net.end);
            let x = g.concat(end, stem);
            let x = g.concat(x, middle);
            let x = conv(g, x, net.combine);
            let x = conv(g, x, net.tail);
            let out = g.op(Op::Shuffle, &[x], 3, 2 * input.h, 2 * input.w, &[2, 4]);
            g.map(Op::RestoreRgb, &[out], &[(net.rgb / 4) as i32])
        }),
    })
}
