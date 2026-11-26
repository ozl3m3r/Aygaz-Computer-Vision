# Animal Image Classification with a CNN

This project builds and evaluates a Convolutional Neural Network (CNN) for classifying images into 10 animal categories using a balanced subset of the **Animals with Attributes 2 (AwA2)** dataset.

The notebook includes dataset preparation, image preprocessing, data augmentation, CNN training, class-wise evaluation, a confusion matrix, and robustness experiments under selected image transformations.

## Results at a Glance

| Evaluation condition | Test accuracy | Test loss |
|---|---:|---:|
| Original test images | **71.08%** | 0.8603 |
| Random brightness manipulation | 69.77% | 0.9279 |
| Brightness + Gray World correction | 55.54% | 1.3817 |
| Edge-overlay transformation | 68.77% | 0.8857 |

The original test set contains 1,300 images. The classification report gives a macro precision of **0.72**, macro recall of **0.71**, and macro F1-score of **0.71**.

### Best and most challenging classes

- **Best F1-scores:** dolphin (0.90) and giant panda (0.90).
- **Lowest recall:** collie (0.52), followed by fox (0.55) and squirrel (0.59).
- Sheep has a recall of 0.79 but a precision of 0.54, meaning that many actual sheep images are detected while some images from other classes are also predicted as sheep.

## Dataset

The notebook selects the following 10 classes from AwA2:

- collie
- dolphin
- elephant
- fox
- giant panda
- moose
- polar bear
- rabbit
- sheep
- squirrel

The notebook retains up to the first 650 image files per class after sorting filenames. The resulting dataset contains 6,500 images (650 per class in the recorded run).

Each image is:
- Loaded with OpenCV.
- Resized to **128 × 128** pixels.
- Converted to `float32` and normalized to the **[0, 1]** range.

### Dataset split

A stratified split with `random_state=42` is used:

| Subset | Images | Per class |
|---|---:|---:|
| Training | 4,550 | 455 |
| Validation | 650 | 65 |
| Test | 1,300 | 130 |
| **Total** | **6,500** | **650** |

The test set is held out from model training and validation-based checkpoint selection.

## Method

### Data augmentation

Two augmentation approaches are applied to the training data:

1. **Offline edge overlay**
   - Applies a 3 × 3 Gaussian blur.
   - Converts the image to grayscale and detects edges using Canny thresholds 100 and 200.
   - Blends the edge map with the original image (80% original image and 20% edge map).
   - Appends one transformed copy of each training image, increasing the training set from 4,550 to 9,100 images.

2. **Online geometric augmentation**
   - Rotation: up to 20 degrees.
   - Width and height shifts: up to 10%.
   - Shear: 0.2.
   - Zoom: 0.2.
   - Horizontal flipping.
   - Empty areas are filled using `fill_mode='nearest'`.

The validation and test images are not passed through the training augmentation generator.

### CNN architecture

The sequential model uses:

1. Input: 128 × 128 × 3.
2. Conv2D: 32 filters, 3 × 3, ReLU.
3. MaxPooling2D: 2 × 2.
4. Conv2D: 64 filters, 3 × 3, ReLU.
5. MaxPooling2D: 2 × 2.
6. Flatten.
7. Dense: 128 units, ReLU.
8. Dropout: 0.3.
9. Dense: 10 units, softmax.

The model has **7,393,610 trainable parameters**. Approximately 99.7% of the parameters are in the Dense(128) layer following Flatten.

### Training configuration

- Optimizer: Adam
- Learning rate: 0.001
- Loss: categorical cross-entropy
- Metric: accuracy
- Maximum epochs: 30
- Batch size: 32
- Early stopping: monitors `val_loss`, patience 7, restores best weights
- Model checkpoint: saves the model when `val_loss` improves

In the saved notebook output, training logs are available through epoch 24. The best recorded validation loss is **0.87086 at epoch 17**, with validation accuracy of **69.69%**.

## Evaluation and Experiments

The notebook evaluates the trained model on the original test set and on three transformed versions:

- **Brightness manipulation:** each test image is multiplied by a randomly sampled factor from [0.5, 1.5], with values clipped to [0, 1]. The random seed is set to 42.
- **Brightness + Gray World:** Gray World channel-mean correction is applied to the brightness-manipulated images. This is a combined condition; the notebook does not report a separate Gray World-only result on original images.
- **Edge overlay:** the same blur-and-Canny edge-overlay transformation used for training augmentation is applied to the original test images.

The notebook also reports:
- Per-class precision, recall, and F1-score.
- A confusion matrix.
- A bar chart comparing test accuracy across all four conditions.
- Training and validation accuracy/loss curves.

## Requirements

The notebook uses:

- Python
- NumPy
- OpenCV (`opencv-python`)
- scikit-learn
- TensorFlow / Keras
- Matplotlib
- Seaborn
- Jupyter Notebook or JupyterLab

Example installation command:

```bash
pip install numpy opencv-python scikit-learn tensorflow matplotlib seaborn jupyter
```

The recorded notebook was run in a Kaggle-style environment. Its dataset input path is:

```text
/kaggle/input/animals-with-attributes-2/Animals_with_Attributes2/JPEGImages
```

To run the notebook elsewhere, download and extract the AwA2 dataset and update `data_dir` in the dataset preparation cell to point to the `JPEGImages` directory.

## Limitations

The results should be interpreted in light of the following limitations:

- Only 10 classes and 650 selected images per class are used.
- The first 650 sorted filenames are retained, rather than selecting a random sample from each class; this may introduce selection bias.
- Results are from a single training run and one stratified train/validation/test split.
- The CNN is a relatively simple baseline, and most parameters are concentrated in its fully connected layer.
- Online augmentation is primarily geometric; brightness, contrast, and colour augmentation are not included.
- The augmentation methods are not isolated in a full ablation study.
- The Gray World experiment is performed after brightness manipulation, so its independent effect on original images is not measured.
- Robustness testing covers only the transformations implemented in the notebook.

## Future Improvements

Potential next steps include more representative dataset sampling, photometric augmentation, augmentation ablation experiments, a lower-parameter architecture using GlobalAveragePooling2D, transfer learning, repeated runs or cross-validation, broader robustness tests, and Grad-CAM visualizations.

These are proposed future experiments; their effectiveness has not been established by the current notebook.


Kaggle: https://www.kaggle.com/code/ozl3m3r/computer-vision
