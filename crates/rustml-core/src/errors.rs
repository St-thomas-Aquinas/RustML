
use std::fmt;

/// Errors produced by the RustML Core tensor engine.
#[derive(Debug, Clone, PartialEq)]
pub enum TensorError {
    /// Number of elements does not match the requested shape.
    ShapeMismatch {
        expected: usize,
        actual: usize,
    },

    /// Two tensors have incompatible shapes.
    IncompatibleShapes {
        left: Vec<usize>,
        right: Vec<usize>,
    },

    /// Tensor dimensions cannot be zero.
    ZeroDimension,

    /// Tensor shape exceeds the supported size.
    ShapeOverflow,

    /// Operation requires a specific number of dimensions.
    InvalidDimensions {
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch { expected, actual } => {
                write!(
                    f,
                    "Shape mismatch: expected {} elements, received {}",
                    expected, actual
                )
            }

            Self::IncompatibleShapes { left, right } => {
                write!(
                    f,
                    "Incompatible tensor shapes: {:?} and {:?}",
                    left, right
                )
            }

            Self::ZeroDimension => {
                write!(f, "Tensor dimensions cannot be zero")
            }

            Self::ShapeOverflow => {
                write!(f, "Tensor shape exceeds the supported size")
            }

            Self::InvalidDimensions { expected, actual } => {
                write!(
                    f,
                    "Invalid dimensions: expected {}, received {}",
                    expected, actual
                )
            }
        }
    }
}

impl std::error::Error for TensorError {}
