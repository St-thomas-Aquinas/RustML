
/// Stores the numerical data belonging to a tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct Storage {
    data: Vec<f32>,
}

impl Storage {
    /// Creates storage from numerical data.
    pub fn new(data: Vec<f32>) -> Self {
        Self { data }
    }

    /// Returns an immutable view of the stored data.
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// Returns a mutable view of the stored data.
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Returns the number of stored elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Checks whether storage is empty.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns the allocated capacity.
    pub fn capacity(&self) -> usize {
        self.data.capacity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_storage() {
        let storage = Storage::new(vec![1.0, 2.0, 3.0]);

        assert_eq!(storage.len(), 3);
        assert_eq!(storage.as_slice(), &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn modifies_storage() {
        let mut storage = Storage::new(vec![1.0, 2.0]);

        storage.as_mut_slice()[0] = 10.0;

        assert_eq!(storage.as_slice(), &[10.0, 2.0]);
    }

    #[test]
    fn detects_empty_storage() {
        let storage = Storage::new(vec![]);

        assert!(storage.is_empty());
    }
}
