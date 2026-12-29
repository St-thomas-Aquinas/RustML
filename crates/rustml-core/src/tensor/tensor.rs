
use crate::error::TensorError;

use super::shape::Shape;
use super::storage::Storage;
use super::layout::Layout;

/// The fundamental multidimensional data structure in RustML.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    storage: Storage,
    shape: Shape,
    layout: Layout,
}

impl Tensor {
    /// Creates a tensor from numerical data and dimensions.
    pub fn new(
        data: Vec<f32>,
        dimensions: Vec<usize>,
    ) -> Result<Self, TensorError> {
        let shape = Shape::new(dimensions)?;

        if shape.num_elements() != data.len() {
            return Err(TensorError::ShapeMismatch {
                expected: shape.num_elements(),
                actual: data.len(),
            });
        }

        let storage = Storage::new(data);
        let layout = Layout::contiguous(&shape);

        Ok(Self {
            storage,
            shape,
            layout,
        })
    }

    /// Returns the tensor's shape.
    pub fn shape(&self) -> &[usize] {
        self.shape.dimensions()
    }

    /// Returns the tensor's numerical data.
    pub fn data(&self) -> &[f32] {
        self.storage.as_slice()
    }

    /// Returns the number of elements.
    pub fn len(&self) -> usize {
        self.storage.len()
    }

    /// Checks whether the tensor contains no elements.
    pub fn is_empty(&self) -> bool {
        self.storage.is_empty()
    }

    /// Returns the number of dimensions.
    pub fn ndim(&self) -> usize {
        self.shape.ndim()
    }
}
