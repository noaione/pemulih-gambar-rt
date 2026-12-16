//! Pack SPAN's merged convolutions as FP32 OHWI weights, each followed by its bias.

use candle_core::Tensor;
use pemulih_gambar_common::ModelFamily;
use pemulih_gambar_common::schema::SPAN_CONFIG;

use crate::pack::Weights;
use crate::{Model, Result};

pub fn export(filters: &[(Tensor, Tensor)]) -> Result<Model> {
    let mut weights = Weights::default();
    for (weight, bias) in filters {
        weights.f32(&weight.permute((0, 2, 3, 1))?)?;
        weights.f32(bias)?;
    }
    Ok(Model {
        family: ModelFamily::SPAN.id(),
        schema: ModelFamily::SPAN.expected_schema(),
        sections: vec![
            (
                1,
                SPAN_CONFIG.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
            (3, weights.bytes),
        ],
    })
}
