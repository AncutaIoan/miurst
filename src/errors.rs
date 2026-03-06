use std::fmt;

/// Custom error type for Miurst database operations.
#[derive(Debug)]
pub enum MiurstError {
    /// I/O errors (file operations, mmap, etc.)
    Io(std::io::Error),
    /// MessagePack serialization/deserialization errors
    MsgPack(rmp_serde::decode::Error),
    /// JSON serialization errors
    Json(serde_json::Error),
    /// Invalid data or corruption detected
    DataIntegrity(String),
    /// Invalid parameters or configuration
    InvalidInput(String),
    /// Index out of bounds or not found
    NotFound(String),
    /// Internal consistency errors
    Internal(String),
}

impl fmt::Display for MiurstError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MiurstError::Io(err) => write!(f, "I/O error: {}", err),
            MiurstError::MsgPack(err) => write!(f, "MessagePack error: {}", err),
            MiurstError::Json(err) => write!(f, "JSON error: {}", err),
            MiurstError::DataIntegrity(msg) => write!(f, "Data integrity error: {}", msg),
            MiurstError::InvalidInput(msg) => write!(f, "Invalid input: {}", msg),
            MiurstError::NotFound(msg) => write!(f, "Not found: {}", msg),
            MiurstError::Internal(msg) => write!(f, "Internal error: {}", msg),
        }
    }
}

impl std::error::Error for MiurstError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            MiurstError::Io(err) => Some(err),
            MiurstError::MsgPack(err) => Some(err),
            MiurstError::Json(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for MiurstError {
    fn from(err: std::io::Error) -> Self {
        MiurstError::Io(err)
    }
}

impl From<rmp_serde::decode::Error> for MiurstError {
    fn from(err: rmp_serde::decode::Error) -> Self {
        MiurstError::MsgPack(err)
    }
}

impl From<serde_json::Error> for MiurstError {
    fn from(err: serde_json::Error) -> Self {
        MiurstError::Json(err)
    }
}

impl From<anyhow::Error> for MiurstError {
    fn from(err: anyhow::Error) -> Self {
        MiurstError::Internal(err.to_string())
    }
}

/// Result type alias for Miurst operations.
pub type Result<T> = std::result::Result<T, MiurstError>;