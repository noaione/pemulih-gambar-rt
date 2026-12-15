//! Kernel-option parsing.

use super::Gaterv2Session;
use crate::error::{InferError, Result};
use crate::kernels::{flag_option, mib_option};
use crate::session::SessionOptions;

const DEFAULT_WORKSPACE_MIB: u64 = 64;

impl Gaterv2Session {
    pub(super) fn parse_options(options: &SessionOptions) -> Result<(bool, u64)> {
        let mut tune_plans = true;
        let mut workspace_limit = DEFAULT_WORKSPACE_MIB << 20;
        for (name, &value) in &options.kernel_options {
            match name.as_str() {
                "tune_plans" => tune_plans = flag_option("GateRV2 option", name, value)?,
                "workspace_mib" => {
                    workspace_limit = mib_option("GateRV2 option", name, value, 1024)?;
                }
                _ => {
                    return Err(InferError::InvalidArgument(format!(
                        "Unknown GateRV2 option: {name} (expected tune_plans or workspace_mib)"
                    )));
                }
            }
        }
        Ok((tune_plans, workspace_limit))
    }
}
