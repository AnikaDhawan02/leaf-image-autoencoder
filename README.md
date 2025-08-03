# 🌿 U-Net Autoencoder for Leaf Image Reconstruction

This project leverages a **U-Net-based autoencoder** for **image reconstruction** of leaf images. The goal is to reconstruct the leaf images from their encoded representations and evaluate the quality of reconstruction using several metrics such as **Mean Squared Error (MSE)**, **Root Mean Squared Error (RMSE)**, and **Reconstruction Accuracy**.

---

## 📂 Dataset

The dataset used for training and evaluation consists of preprocessed **grayscale leaf images**. Each image has dimensions of **256x256 pixels**.

- **Total Images**: 5,154 images
- **Training Set**: 3,607 images
- **Test Set**: 1,547 images
- **Image Format**: Grayscale, normalized to the range [0, 1]
- The images are loaded from a **`.npy`** file for processing.

---

## 📌 Project Workflow

This project is divided into the following stages:

### 1. **Data Loading & Preprocessing**
   - **Loading**: Mount Google Drive and load the dataset from the `.npy` file.
   - **Normalization**: Rescale pixel values to the range [0, 1].
   - **Reshaping**: Convert images to a shape of `(256, 256, 1)` for compatibility with the U-Net model.
   - **Train-Test Split**: The dataset is split into **70% training** and **30% test** sets.

### 2. **U-Net Autoencoder Model**
   The model is based on the **U-Net architecture**. It consists of an **encoder** to extract features and a **decoder** to reconstruct the input image. The structure includes:
   - **Encoder**: A series of convolutional layers and pooling operations to reduce dimensionality.
   - **Bottleneck**: Captures the compressed features of the input.
   - **Decoder**: Uses upsampling and convolution to reconstruct the image.
   - **Regularization**: Includes **dropout** and **L2 regularization** to prevent overfitting.
   - **Activation**: The final layer uses a **sigmoid** activation to output pixel values between [0, 1].

### 3. **Model Training**
   - **Optimizer**: Adam optimizer with a learning rate of 1e-4.
   - **Loss Function**: Binary Cross-Entropy loss, suitable for pixel-wise tasks.
   - **Metrics**: Mean Squared Error (MSE) is used to evaluate reconstruction accuracy.
   - **EarlyStopping**: Stops training if the validation loss does not improve.
   - **Data Augmentation**: (Optional) Includes random transformations like rotation, shifting, and zooming.

### 4. **Model Evaluation**
   - **Reconstruction Error**: MSE and RMSE are used to assess the model’s ability to reconstruct test images.
   - **Error Distribution**: A histogram showing the distribution of reconstruction errors (MSE).
   - **Visualization**: Side-by-side comparisons of original and reconstructed images.
   - **Reconstruction Accuracy**: Calculates the proportion of test images with reconstruction errors below a dynamic threshold.

### 5. **Model Saving**
   - The trained model is saved as **`unet_autoencoder_256x256.h5`** for future use and inference.

---

## 🔧 Dependencies

To run this project, the following libraries are required:

```bash
pip install numpy matplotlib scikit-learn tensorflow
````
---


## 📊 Example: Visualizing a Sample Image

You can visualize the reconstruction of a specific image from the test set with the following code:

```python
# Choose an index from the test set (e.g., 780)
index = 780

# Predict the reconstruction of the image
reconstructed = autoencoder.predict(np.expand_dims(x_test[index], axis=0))

# Plot the original and reconstructed images
plt.figure(figsize=(8, 4))

# Original image
plt.subplot(1, 2, 1)
plt.imshow(x_test[index].squeeze(), cmap='gray')
plt.title("Original")
plt.axis('off')

# Reconstructed image
plt.subplot(1, 2, 2)
plt.imshow(reconstructed[0].squeeze(), cmap='gray')
plt.title("Reconstructed")
plt.axis('off')

plt.tight_layout()
plt.show()
```
---

## 🧪 Key Results

### 1. **Reconstruction Accuracy**
   - **Reconstruction Accuracy**: 91.47%  
     This means that 91.47% of the test images have reconstruction errors below the dynamic threshold, indicating that the autoencoder successfully reconstructed most images.

### 2. **Dynamic Threshold**
   - **Dynamic Threshold (mean + 1.5 * std)**: 0.000042  
     The dynamic threshold is the cutoff for considering an image as "accurately reconstructed." This threshold is based on the mean and standard deviation of the reconstruction errors (MSE) from the test set.

### 3. **Mean Error**
   - **Mean Error**: 0.000019  
     The average reconstruction error across all test images. The low value indicates that the autoencoder has performed well on average.

### 4. **Standard Deviation of Error**
   - **Standard Deviation of Error**: 0.000016  
     This shows how much the reconstruction errors vary across different test images. The small standard deviation suggests that the model consistently performs well across the dataset.

---

## 📌 Notes

- This project focuses on **image reconstruction** and is not intended for **image generation**. The goal is to accurately reconstruct the input leaf images, not create entirely new ones.
- The model is currently designed for **grayscale leaf images**. Future extensions could involve working with **multi-channel (RGB)** or **multi-spectral** images.
- Reconstruction accuracy heavily depends on the quality and variability of the input dataset. Consider augmenting the dataset with more diverse leaf images for better generalization.
- The **dynamic threshold** used for measuring reconstruction accuracy could be adjusted depending on the use case (e.g., using a lower factor to be stricter on what counts as "accurately reconstructed").
- The model can be extended for other **image-related tasks** such as **anomaly detection** (e.g., detecting damaged or missing leaves) or **image compression**.

---

## ✅ To Do / Future Improvements

1. **Denoising Autoencoder**:  
   Implement a **denoising autoencoder** variant to remove noise from leaf images, which could improve reconstruction quality, especially if the input images contain noise.

2. **Generative Models**:  
   Experiment with **Variational Autoencoders (VAEs)** or **Generative Adversarial Networks (GANs)** for generating entirely new leaf images. This would allow the model to not just reconstruct but also create novel leaf images based on learned features.

3. **Augmentation**:  
   Expand data augmentation techniques to include domain-specific transformations such as varying leaf shapes, textures, or backgrounds. This could help improve the model's robustness and generalize better to unseen data.

4. **Multi-Channel Image Support**:  
   Extend the model to support **RGB** leaf images or even **multi-spectral data** (e.g., infrared or near-infrared images) to capture richer information from the leaves for more advanced analysis.
