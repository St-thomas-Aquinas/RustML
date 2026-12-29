
use crate::error::TensorError;
use super::super::Tensor;

/// Checks whether two tensors have identical shapes.
fn validate_shapes(
    left: &Tensor,
    right: &Tensor,
) -> Result<(), TensorError> {
    if left.shape() != right.shape() {
        return Err(TensorError::IncompatibleShapes {
            left: left.shape().to_vec(),
            right: right.shape().to_vec(),
        });
    }

    Ok(())
}

/// Performs element-wise addition.
pub fn add(
    left: &Tensor,
    right: &Tensor,
) -> Result<Tensor, TensorError> {
    validate_shapes(left, right)?;

    let data = left
        .data()
        .iter()
        .zip(right.data().iter())
        .map(|(a, b)| a + b)
        .collect();

    Tensor::new(data, left.shape().to_vec())
}

/// Performs element-wise subtraction.
pub fn subtract(
    left: &Tensor,
    right: &Tensor,
) -> Result<Tensor, TensorError> {
    validate_shapes(left, right)?;

    let data = left
        .data()
        .iter()
        .zip(right.data().iter())
        .map(|(a, b)| a - b)
        .collect();

    Tensor::new(data, left.shape().to_vec())
}

/// Performs element-wise multiplication.
pub fn multiply(
    left: &Tensor,
    right: &Tensor,
) -> Result<Tensor, TensorError> {
    validate_shapes(left, right)?;

    let data = left
        .data()
        .iter()
        .zip(right.data().iter())
        .map(|(a, b)| a * b)
        .collect();

    Tensor::new(data, left.shape().to_vec())
}

/// Performs element-wise division.
pub fn divide(
    left: &Tensor,
    right: &Tensor,
) -> Result<Tensor, TensorError> {
    validate_shapes(left, right)?;

    let data = left
        .data()
        .iter()
        .zip(right.data().iter())
        .map(|(a, b)| a / b)
        .collect();

    Tensor::new(data, left.shape().to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds_tensors() {
        let a = Tensor::new(vec![1.0, 2.0], vec![2]).unwrap();
        let b = Tensor::new(vec![3.0, 4.0], vec![2]).unwrap();

        let result = add(&a, &b).unwrap();

        assert_eq!(result.data(), &[4.0, 6.0]);
    }

    #[test]
    fn subtracts_tensors() {
        let a = Tensor::new(vec![5.0, 8.0], vec![2]).unwrap();
        let b = Tensor::new(vec![2.0, 3.0], vec![2]).unwrap();

        let result = subtract(&a, &b).unwrap();

        assert_eq!(result.data(), &[3.0, 5.0]);
    }

    #[test]
    fn multiplies_tensors() {
        let a = Tensor::new(vec![2.0, 3.0], vec![2]).unwrap();
        let b = Tensor::new(vec![4.0, 5.0], vec![2]).unwrap();

        let result = multiply(&a, &b).unwrap();

        assert_eq!(result.data(), &[8.0, 15.0]);
    }

    #[test]
    fn divides_tensors() {
        let a = Tensor::new(vec![10.0, 20.0], vec![2]).unwrap();
        let b = Tensor::new(vec![2.0, 4.0], vec![2]).unwrap();

        let result = divide(&a, &b).unwrap();

        assert_eq!(result.data(), &[5.0, 5.0]);
    }

    #[test]
    fn rejects_incompatible_shapes() {
        let a = Tensor::new(vec![1.0, 2.0], vec![2]).unwrap();
        let b = Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap();

        assert!(add(&a, &b).is_err());
    }
}
