//! Pack FDAT parameters as FP32 in `FdatLayoutSpec::parameter_counts` order.

use candle_core::Tensor;
use pemulih_gambar_common::ModelFamily;
use pemulih_gambar_common::schema::FdatLayoutSpec;

use crate::pack::Weights;
use crate::{Model, Result};

pub fn export(spec: &FdatLayoutSpec, parameters: &[Tensor]) -> Result<Model> {
    let mut weights = Weights::default();
    for tensor in parameters {
        weights.f32(tensor)?;
    }
    Ok(Model {
        family: ModelFamily::FDAT.id(),
        schema: ModelFamily::FDAT.expected_schema(),
        sections: vec![
            (
                1,
                spec.fields().iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
            (3, weights.bytes),
        ],
    })
}
