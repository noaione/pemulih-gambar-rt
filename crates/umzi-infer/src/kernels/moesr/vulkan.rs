use super::*;
use crate::kernels::vulkan::*;

pub(in crate::kernels) fn model(package: &ModelPackage) -> Result<Model> {
    let net = network::Network::new(false, false);
    validate(package, &CONFIGURATION, net.bytes)?;

    Ok(Model {
        shader: umzi_vulkan::shaders::MOESR_BASELINE,
        info: umzi_common::ModelInfo {
            kernel: "moesr",
            scale: 4,
            context: 0,
        },
        constraints: umzi_common::TilingConstraints {
            alignment: 2,
            minimum: 2,
            internal_border: 0,
            fixed_spatial_through: 0,
        },
        forward: Box::new(move |g, input| {
            let conv = |g: &mut Graph, x, c, f: network::Filter| {
                g.conv(x, c, [3, 3], f.weight, f.bias, FilterLayout::HalfOhwi)
            };
            let run = |g: &mut Graph, mut x: Tensor, blocks: &[network::Block], hidden: i32| {
                for b in blocks {
                    let norm = g.map(
                        Op::LayerNorm,
                        &[x],
                        &[(b.norm_weight / 4) as i32, (b.norm_bias / 4) as i32],
                    );
                    let expanded = conv(g, norm, hidden * 2, b.expand);
                    let mut inputs = vec![expanded];
                    for (i, (f, k)) in [(b.square, [3, 3]), (b.row, [1, 11]), (b.column, [11, 1])]
                        .into_iter()
                        .enumerate()
                    {
                        let slice = g.op(
                            Op::Slice,
                            &[expanded],
                            8,
                            x.h,
                            x.w,
                            &[2 * hidden - 24 + i as i32 * 8],
                        );
                        inputs.push(g.conv(slice, 8, k, f.weight, f.bias, FilterLayout::Depthwise));
                    }
                    let gate = g.op(Op::MishInception, &inputs, hidden, x.h, x.w, &[8]);
                    let projected = conv(g, gate, 64, b.project);
                    x = g.map(
                        Op::MishScaledResidual,
                        &[projected, x],
                        &[(b.gamma / 4) as i32],
                    );
                }
                x
            };
            let pad = g.op(
                Op::ReflectPad,
                &[input],
                3,
                input.h + input.h % 2,
                input.w + input.w % 2,
                &[],
            );
            let init = conv(g, pad, 64, net.first);
            let mut x = init;
            for group in &net.groups {
                x = run(g, x, &group.full, 170);
                let down = conv(g, x, 16, group.down);
                let low = g.op(Op::LeakyUnshuffle, &[down], 64, x.h / 2, x.w / 2, &[]);
                let low = run(g, low, &group.reduced, 96);
                let up = conv(g, low, 256, group.up);
                let up = g.shuffle(up, 2, 64);
                x = g.map(Op::LeakyResidual, &[up, x], &[]);
            }
            x = g.add(x, init);
            let tail = conv(g, x, 48, net.last);
            g.op(Op::Shuffle, &[tail], 3, input.h * 4, input.w * 4, &[4])
        }),
    })
}
