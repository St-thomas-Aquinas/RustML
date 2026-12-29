
use crate::error::TensorError;

/// Describes the dimensions of a RustML tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shape {
    dimensions: Vec<usize>,
    num_elements: usize,
}

impl Shape {
    /// Creates a new tensor shape.
    pub fn new(dimensions: Vec<usize>) -> Result<Self, TensorError> {
        if dimensions.iter().any(|&dimension| dimension == 0) {
            return Err(TensorError::ZeroDimension);
        }

        let num_elements = dimensions
            .iter()
            .try_fold(1usize, |total, &dimension| {
                total.checked_mul(dimension)
            })
            .ok_or(TensorError::ShapeOverflow)?;

        Ok(Self {
            dimensions,
            num_elements,
        })
    }

    /// Returns the dimensions.
    pub fn dimensions(&self) -> &[usize] {
        &self.dimensions
    }

    /// Returns the total number of elements.
    pub fn num_elements(&self) -> usize {
        self.num_elements
    }

    /// Returns the number of dimensions.
    pub fn ndim(&self) -> usize {
        self.dimensions.len()
    }

    /// Returns true if the shape represents a scalar.
    pub fn is_scalar(&self) -> bool {
        self.dimensions.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_matrix_shape() {
        let shape = Shape::new(vec![3, 4]).unwrap();

        assert_eq!(shape.dimensions(), &[3, 4]);
        assert_eq!(shape.num_elements(), 12);
        assert_eq!(shape.ndim(), 2);
    }

    #[test]
    fn rejects_zero_dimensions() {
        let result = Shape::new(vec![2, 0, 3]);

        assert_eq!(result, Err(TensorError::ZeroDimension));
    }

    #[test]
    fn detects_shape_overflow() {
        let result = Shape::new(vec![usize::MAX, 2]);

        assert_eq!(result, Err(TensorError::ShapeOverflow));
    }

    #[test]
    fn supports_scalar_shape() {
        let shape = Shape::new(vec![]).unwrap();

        assert!(shape.is_scalar());
        assert_eq!(shape.num_elements(), 1);
    }
}
