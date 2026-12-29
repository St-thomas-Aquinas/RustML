use std::fmt;

/// Errors returned by RustML tensor operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    ShapeMismatch {
        expected: usize,
        actual: usize,
    },
    InvalidShape(String),
    IncompatibleShapes {
        left: Vec<usize>,
        right: Vec<usize>,
    },
    UnsupportedOperation(String),
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch { expected, actual } => {
                write!(f, "Shape mismatch: expected {expected} elements, got {actual}")
            }
            Self::InvalidShape(message) => write!(f, "Invalid shape: {message}"),
            Self::IncompatibleShapes { left, right } => {
                write!(f, "Incompatible shapes: {left:?} and {right:?}")
            }
            Self::UnsupportedOperation(message) => {
                write!(f, "Unsupported operation: {message}")
            }
        }
    }
}

impl std::error::Error for TensorError {}
