use thiserror::Error;

pub type Result<T> = std::result::Result<T, CommonError>;

#[derive(Debug, Error)]
pub enum CommonError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("{0}")]
    InvalidFormat(String),

    #[error("{0}")]
    InvalidInput(String),

    #[error("Out of memory: {0}")]
    Allocation(String),
}
