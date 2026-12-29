
use super::shape::Shape;

/// Describes how tensor elements are arranged in memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    strides: Vec<usize>,
    offset: usize,
}

impl Layout {
    /// Creates a contiguous row-major memory layout.
    pub fn contiguous(shape: &Shape) -> Self {
        let dimensions = shape.dimensions();
        let mut strides = vec![1; dimensions.len()];

        let mut stride = 1;

        for index in (0..dimensions.len()).rev() {
            strides[index] = stride;
            stride *= dimensions[index];
        }

        Self {
            strides,
            offset: 0,
        }
    }

    /// Returns the tensor strides.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Returns the starting memory offset.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Returns the number of dimensions.
    pub fn ndim(&self) -> usize {
        self.strides.len()
    }

    /// Converts multidimensional indices into a storage index.
    pub fn calculate_offset(
        &self,
        indices: &[usize],
        shape: &Shape,
    ) -> Option<usize> {
        if indices.len() != self.strides.len() {
            return None;
        }

        let mut position = self.offset;

        for (index, (&coordinate, &stride)) in indices
            .iter()
            .zip(self.strides.iter())
            .enumerate()
        {
            if coordinate >= shape.dimensions()[index] {
                return None;
            }

            position += coordinate * stride;
        }

        Some(position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_contiguous_layout() {
        let shape = Shape::new(vec![2, 3]).unwrap();
        let layout = Layout::contiguous(&shape);

        assert_eq!(layout.strides(), &[3, 1]);
        assert_eq!(layout.offset(), 0);
    }

    #[test]
    fn calculates_storage_offset() {
        let shape = Shape::new(vec![2, 3]).unwrap();
        let layout = Layout::contiguous(&shape);

        assert_eq!(layout.calculate_offset(&[1, 2], &shape), Some(5));
    }

    #[test]
    fn rejects_out_of_bounds_indices() {
        let shape = Shape::new(vec![2, 3]).unwrap();
        let layout = Layout::contiguous(&shape);

        assert_eq!(layout.calculate_offset(&[2, 0], &shape), None);
    }
}
