use rustml_core::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let tensor = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        vec![2, 3],
    )?;

    let reshaped = tensor.reshape(vec![3, 2])?;

    println!("Original shape: {:?}", tensor.shape());
    println!("New shape:      {:?}", reshaped.shape());
    println!("Data:           {:?}", reshaped.data());

    Ok(())
}
