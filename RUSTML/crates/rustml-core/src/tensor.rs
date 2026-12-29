use crate::error::TensorError;

/// A dense, contiguous, row-major tensor containing `f32` values.
///
/// This first version owns its data and does not yet support views or strides.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    data: Vec<f32>,
    shape: Vec<usize>,
}

impl Tensor {
    fn element_count(shape: &[usize]) -> Result<usize, TensorError> {
        shape.iter().try_fold(1usize, |total, &dim| {
            if dim == 0 {
                return Err(TensorError::InvalidShape);
            }
            total.checked_mul(dim).ok_or(TensorError::SizeOverflow)
        })
    }

    /// Creates a tensor after validating that `data.len()` matches `shape`.
    ///
    /// An empty shape represents a scalar and therefore expects one element.
    pub fn from_vec(data: Vec<f32>, shape: Vec<usize>) -> Result<Self, TensorError> {
        let expected = Self::element_count(&shape)?;
        if data.len() != expected {
            return Err(TensorError::ShapeMismatch);
        }
        Ok(Self { data, shape })
    }

    /// Creates a tensor filled with zeros.
    pub fn zeros(shape: Vec<usize>) -> Result<Self, TensorError> {
        let count = Self::element_count(&shape)?;
        Ok(Self { data: vec![0.0; count], shape })
    }

    /// Creates a tensor filled with ones.
    pub fn ones(shape: Vec<usize>) -> Result<Self, TensorError> {
        let count = Self::element_count(&shape)?;
        Ok(Self { data: vec![1.0; count], shape })
    }

    /// Returns the tensor dimensions.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the underlying contiguous data.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Returns the number of stored elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns whether the tensor contains no elements.
    ///
    /// Valid tensors in this version always contain at least one element.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Adds two tensors element by element. Shapes must match exactly.
    pub fn add(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.ensure_same_shape(other)?;
        let data = self.data.iter()
            .zip(&other.data)
            .map(|(a, b)| a + b)
            .collect();
        Tensor::from_vec(data, self.shape.clone())
    }

    /// Multiplies two tensors element by element. Shapes must match exactly.
    pub fn multiply(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.ensure_same_shape(other)?;
        let data = self.data.iter()
            .zip(&other.data)
            .map(|(a, b)| a * b)
            .collect();
        Tensor::from_vec(data, self.shape.clone())
    }

    /// Performs matrix multiplication for two rank-2 tensors.
    pub fn matmul(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        if self.shape.len() != 2 || other.shape.len() != 2 {
            return Err(TensorError::InvalidDimensions);
        }

        let rows = self.shape[0];
        let inner = self.shape[1];
        let other_rows = other.shape[0];
        let cols = other.shape[1];

        if inner != other_rows {
            return Err(TensorError::DimensionMismatch);
        }

        // Check the output size before allocating its buffer.
        let output_shape = vec![rows, cols];
        let output_len = Self::element_count(&output_shape)?;
        let mut output = vec![0.0; output_len];

        for i in 0..rows {
            for j in 0..cols {
                let mut sum = 0.0;
                for k in 0..inner {
                    sum += self.data[i * inner + k] * other.data[k * cols + j];
                }
                output[i * cols + j] = sum;
            }
        }

        Tensor::from_vec(output, output_shape)
    }

    fn ensure_same_shape(&self, other: &Tensor) -> Result<(), TensorError> {
        if self.shape != other.shape {
            return Err(TensorError::DimensionMismatch);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_tensor_and_reports_shape() {
        let tensor = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        assert_eq!(tensor.shape(), &[2, 2]);
        assert_eq!(tensor.len(), 4);
        assert!(!tensor.is_empty());
    }

    #[test]
    fn creates_zeros_and_ones() {
        assert_eq!(Tensor::zeros(vec![2, 2]).unwrap().data(), &[0.0; 4]);
        assert_eq!(Tensor::ones(vec![3]).unwrap().data(), &[1.0; 3]);
    }

    #[test]
    fn adds_elementwise() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        let b = Tensor::from_vec(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2]).unwrap();
        assert_eq!(a.add(&b).unwrap().data(), &[6.0, 8.0, 10.0, 12.0]);
    }

    #[test]
    fn multiplies_elementwise() {
        let a = Tensor::from_vec(vec![2.0, 3.0], vec![2]).unwrap();
        let b = Tensor::from_vec(vec![4.0, 5.0], vec![2]).unwrap();
        assert_eq!(a.multiply(&b).unwrap().data(), &[8.0, 15.0]);
    }

    #[test]
    fn multiplies_matrices() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
        let b = Tensor::from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], vec![3, 2]).unwrap();
        let result = a.matmul(&b).unwrap();
        assert_eq!(result.shape(), &[2, 2]);
        assert_eq!(result.data(), &[58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn rejects_data_shape_mismatch() {
        let result = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![2, 2]);
        assert_eq!(result.unwrap_err(), TensorError::ShapeMismatch);
    }

    #[test]
    fn rejects_incompatible_matrix_dimensions() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        let b = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3, 1]).unwrap();
        assert_eq!(a.matmul(&b).unwrap_err(), TensorError::DimensionMismatch);
    }

    #[test]
    fn rejects_zero_sized_dimensions() {
        assert_eq!(Tensor::zeros(vec![2, 0]).unwrap_err(), TensorError::InvalidShape);
    }
}
