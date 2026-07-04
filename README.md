## Model Architecture

The proposed model is a Convolutional Neural Network (CNN) developed using TensorFlow/Keras for multiclass brain tumor classification. MRI images are resized to **224 × 224** pixels and loaded using `image_dataset_from_directory()` with a batch size of **32**.

### Data Preprocessing
- Images resized to **224 × 224**
- Pixel values normalized to the range **[0,1]** using `Rescaling(1./255)`
- Dataset optimized with `prefetch()` for faster data loading

### Data Augmentation
To improve generalization and reduce overfitting, the following augmentation techniques are applied during training:
- Random Horizontal Flip
- Random Rotation (±10%)
- Random Zoom (10%)

### CNN Architecture
The model consists of:
- 4 Convolutional Layers (32, 64, 128, and 256 filters)
- Batch Normalization after each convolution layer
- Max Pooling for spatial dimensionality reduction
- Global Average Pooling to reduce model parameters
- Fully Connected Dense Layer (256 neurons, ReLU activation)
- Dropout (0.5) for regularization
- Softmax Output Layer with 4 neurons for multiclass classification

### Model Compilation
- **Optimizer:** Adam
- **Loss Function:** Sparse Categorical Crossentropy
- **Evaluation Metric:** Accuracy

### Training Strategy
The model is trained using:
- **EarlyStopping** to stop training when validation accuracy stops improving.
- **ReduceLROnPlateau** to reduce the learning rate when validation loss plateaus.

### Model Evaluation
Performance is evaluated on the testing dataset using classification accuracy and loss.

### Prediction
A new MRI image is resized, normalized, and passed through the trained model to predict one of the four brain tumor classes.

### Model Saving
The trained model is saved in TensorFlow's native `.keras` format:

```python
model.save("brain_tumor_model.keras")
```

This preserves the model architecture, trained weights, and optimizer state for future inference or further training.
