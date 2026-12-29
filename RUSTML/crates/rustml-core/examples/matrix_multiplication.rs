use rustml_core::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        vec![2, 3],
    )?;

    let b = Tensor::from_vec(
        vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        vec![3, 2],
    )?;

    let result = a.matmul(&b)?;

    println!("Shape: {:?}", result.shape());
    println!("Data:  {:?}", result.data());
    Ok(())
}
