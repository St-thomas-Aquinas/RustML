use crate::TensorError;

/// A contiguous, row-major tensor containing `f32` values.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    data: Vec<f32>,
    shape: Vec<usize>,
}

impl Tensor {
    fn element_count(shape: &[usize]) -> Result<usize, TensorError> {
        if shape.contains(&0) {
            return Err(TensorError::InvalidShape(
                "Zero-sized dimensions are not supported yet".into(),
            ));
        }

        shape.iter().try_fold(1usize, |count, &dimension| {
            count.checked_mul(dimension).ok_or_else(|| {
                TensorError::InvalidShape("Tensor is too large".into())
            })
        })
    }

    /// Creates a tensor from data and a shape.
    pub fn from_vec(data: Vec<f32>, shape: Vec<usize>) -> Result<Self, TensorError> {
        let expected = Self::element_count(&shape)?;

        if data.len() != expected {
            return Err(TensorError::ShapeMismatch {
                expected,
                actual: data.len(),
            });
        }

        Ok(Self { data, shape })
    }

    /// Creates a tensor filled with zeros.
    pub fn zeros(shape: Vec<usize>) -> Result<Self, TensorError> {
        let count = Self::element_count(&shape)?;
        Ok(Self {
            data: vec![0.0; count],
            shape,
        })
    }

    /// Creates a tensor filled with ones.
    pub fn ones(shape: Vec<usize>) -> Result<Self, TensorError> {
        let count = Self::element_count(&shape)?;
        Ok(Self {
            data: vec![1.0; count],
            shape,
        })
    }

    /// Returns the tensor dimensions.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the tensor's contiguous data.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Returns the number of elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns whether the tensor has no elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Adds two tensors with identical shapes element by element.
    pub fn add(&self, other: &Self) -> Result<Self, TensorError> {
        if self.shape != other.shape {
            return Err(TensorError::IncompatibleShapes {
                left: self.shape.clone(),
                right: other.shape.clone(),
            });
        }

        let data = self.data.iter()
            .zip(&other.data)
            .map(|(a, b)| a + b)
            .collect();

        Ok(Self {
            data,
            shape: self.shape.clone(),
        })
    }

    /// Multiplies two tensors element by element.
    pub fn multiply(&self, other: &Self) -> Result<Self, TensorError> {
        if self.shape != other.shape {
            return Err(TensorError::IncompatibleShapes {
                left: self.shape.clone(),
                right: other.shape.clone(),
            });
        }

        let data = self.data.iter()
            .zip(&other.data)
            .map(|(a, b)| a * b)
            .collect();

        Ok(Self {
            data,
            shape: self.shape.clone(),
        })
    }

    /// Multiplies two 2D tensors using matrix multiplication.
    pub fn matmul(&self, other: &Self) -> Result<Self, TensorError> {
        if self.shape.len() != 2 || other.shape.len() != 2 {
            return Err(TensorError::UnsupportedOperation(
                "Matrix multiplication currently requires two 2D tensors".into(),
            ));
        }

        let (rows, inner) = (self.shape[0], self.shape[1]);
        let (other_inner, cols) = (other.shape[0], other.shape[1]);

        if inner != other_inner {
            return Err(TensorError::IncompatibleShapes {
                left: self.shape.clone(),
                right: other.shape.clone(),
            });
        }

        let output_size = rows.checked_mul(cols).ok_or_else(|| {
            TensorError::InvalidShape("Output tensor is too large".into())
        })?;
        let mut output = vec![0.0; output_size];

        for i in 0..rows {
            for j in 0..cols {
                let mut sum = 0.0;
                for k in 0..inner {
                    sum += self.data[i * inner + k] * other.data[k * cols + j];
                }
                output[i * cols + j] = sum;
            }
        }

        Ok(Self {
            data: output,
            shape: vec![rows, cols],
        })
    }

    /// Changes the tensor shape without changing its element order.
    ///
    /// The requested shape must contain exactly the same number of elements.
    /// This initial implementation clones the data; a future strided storage
    /// implementation can support zero-copy reshape where possible.
    pub fn reshape(&self, new_shape: Vec<usize>) -> Result<Self, TensorError> {
        let new_count = Self::element_count(&new_shape)?;

        if new_count != self.data.len() {
            return Err(TensorError::ShapeMismatch {
                expected: self.data.len(),
                actual: new_count,
            });
        }

        Ok(Self {
            data: self.data.clone(),
            shape: new_shape,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_tensor() {
        let tensor = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        assert_eq!(tensor.shape(), &[2, 2]);
        assert_eq!(tensor.len(), 4);
    }

    #[test]
    fn creates_zeros_and_ones() {
        let zeros = Tensor::zeros(vec![2, 2]).unwrap();
        let ones = Tensor::ones(vec![2, 2]).unwrap();
        assert_eq!(zeros.data(), &[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(ones.data(), &[1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn adds_tensors() {
        let a = Tensor::from_vec(vec![1.0, 2.0], vec![2]).unwrap();
        let b = Tensor::from_vec(vec![3.0, 4.0], vec![2]).unwrap();
        assert_eq!(a.add(&b).unwrap().data(), &[4.0, 6.0]);
    }

    #[test]
    fn multiplies_tensors() {
        let a = Tensor::from_vec(vec![2.0, 3.0], vec![2]).unwrap();
        let b = Tensor::from_vec(vec![4.0, 5.0], vec![2]).unwrap();
        assert_eq!(a.multiply(&b).unwrap().data(), &[8.0, 15.0]);
    }

    #[test]
    fn multiplies_matrices() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        let b = Tensor::from_vec(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2]).unwrap();
        let result = a.matmul(&b).unwrap();
        assert_eq!(result.shape(), &[2, 2]);
        assert_eq!(result.data(), &[19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn rejects_wrong_data_length() {
        assert!(Tensor::from_vec(vec![1.0, 2.0], vec![2, 2]).is_err());
    }

    #[test]
    fn rejects_incompatible_matrix_shapes() {
        let a = Tensor::ones(vec![2, 3]).unwrap();
        let b = Tensor::ones(vec![2, 2]).unwrap();
        assert!(a.matmul(&b).is_err());
    }

    #[test]
    fn rejects_zero_dimensions() {
        assert!(Tensor::zeros(vec![2, 0]).is_err());
    }

    #[test]
    fn reshapes_tensor() {
        let tensor = Tensor::from_vec(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![2, 3],
        ).unwrap();

        let reshaped = tensor.reshape(vec![3, 2]).unwrap();

        assert_eq!(reshaped.shape(), &[3, 2]);
        assert_eq!(reshaped.data(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn reshape_preserves_original_tensor() {
        let tensor = Tensor::ones(vec![2, 3]).unwrap();
        let _reshaped = tensor.reshape(vec![3, 2]).unwrap();
        assert_eq!(tensor.shape(), &[2, 3]);
    }

    #[test]
    fn rejects_invalid_reshape_size() {
        let tensor = Tensor::ones(vec![2, 3]).unwrap();
        assert!(tensor.reshape(vec![2, 4]).is_err());
    }

    #[test]
    fn rejects_zero_dimension_reshape() {
        let tensor = Tensor::ones(vec![2, 3]).unwrap();
        assert!(tensor.reshape(vec![0, 6]).is_err());
    }
}
