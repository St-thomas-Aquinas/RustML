use rustml_core::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2])?;
    let b = Tensor::from_vec(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2])?;
    let result = a.matmul(&b)?;

    println!("RustML Matrix Multiplication");
    println!("Shape: {:?}", result.shape());
    println!("Data:  {:?}", result.data());

    Ok(())
}
