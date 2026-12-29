use std::fmt;

/// Errors returned by tensor construction and operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    ShapeMismatch,
    InvalidShape,
    DimensionMismatch,
    InvalidDimensions,
    SizeOverflow,
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch => write!(f, "tensor data length does not match its shape"),
            Self::InvalidShape => write!(f, "zero-sized dimensions are not supported"),
            Self::DimensionMismatch => write!(f, "tensor dimensions are incompatible"),
            Self::InvalidDimensions => write!(f, "operation requires two-dimensional tensors"),
            Self::SizeOverflow => write!(f, "tensor element count exceeds supported limits"),
        }
    }
}

impl std::error::Error for TensorError {}
