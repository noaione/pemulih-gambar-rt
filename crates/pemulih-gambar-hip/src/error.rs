//! HIP backend errors.

use std::fmt;

#[derive(Debug)]
pub enum Error {
    Load(String),
    Status {
        operation: &'static str,
        code: i32,
        reason: String,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Load(message) => f.write_str(message),
            Self::Status {
                operation,
                code,
                reason,
            } => write!(f, "{operation}: {reason} ({code})"),
        }
    }
}

impl std::error::Error for Error {}

impl Error {
    pub fn is_out_of_memory(&self) -> bool {
        const HIP_ERROR_OUT_OF_MEMORY: i32 = 2;
        matches!(
            self,
            Self::Status {
                code: HIP_ERROR_OUT_OF_MEMORY,
                ..
            }
        )
    }
}

pub type Result<T> = std::result::Result<T, Error>;
