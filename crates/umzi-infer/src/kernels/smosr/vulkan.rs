use super::*;
use crate::kernels::vulkan::*;

pub(in crate::kernels) fn model(package: &ModelPackage) -> Result<Model> {
    let layout = if package.schema == 1 {
        FilterLayout::HalfOhwi
    } else {
        FilterLayout::Ohwi
    };
    let net = network::Network::new(if package.schema == 1 { 2 } else { 4 });
    validate(package, &CONFIGURATION, net.bytes)?;

    Ok(Model {
        shader: umzi_vulkan::shaders::SMOSR_BASELINE,
        info: umzi_common::ModelInfo {
            kernel: "smosr",
            scale: 2,
            context: 0,
        },
        constraints: umzi_common::TilingConstraints {
            alignment: 1,
            minimum: 3,
            internal_border: 4,
            fixed_spatial_through: 0,
        },
        forward: Box::new(move |g, input| {
            let conv = |g: &mut Graph, x, f: network::Filter| {
                g.conv(x, f.cout, [f.k; 2], f.weight, f.bias, layout)
            };
            let pad = g.op(Op::ReflectPad, &[input], 8, input.h + 4, input.w + 4, &[2]);
            let rgb = conv(g, pad, net.rgb);
            let mut state = pad;
            let mut skip = conv(g, pad, net.first_skip);
            let mut middle = skip;
            for (i, block) in net.blocks.iter().enumerate() {
                let mut x = state;
                for &f in &block[..2] {
                    x = conv(g, x, f);
                    x = g.map(Op::Silu, &[x], &[]);
                }
                x = conv(g, x, block[2]);
                if i == 2 {
                    middle = state;
                }
                state = g.op(Op::TanhGate, &[x, skip], 48, x.h, x.w, &[]);
                if i == 4 {
                    state = g.add(state, middle);
                }
                skip = state;
            }
            let body = conv(g, state, net.end);
            let joined = g.op(Op::Join, &[rgb, body], 64, pad.h, pad.w, &[12, 48]);
            let tail = conv(g, joined, net.tail);
            g.op(Op::Shuffle, &[tail], 3, input.h * 2, input.w * 2, &[2, 2])
        }),
    })
}
