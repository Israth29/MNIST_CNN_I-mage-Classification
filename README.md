# MNIST Digit Classification using Convolutional Neural Network

A hands-on deep learning practice project for classifying handwritten digits from the **MNIST dataset** using a Convolutional Neural Network (CNN).

The project covers the complete image classification workflow, including raw MNIST data loading, dataset validation, pixel analysis, preprocessing, CNN model development, training, evaluation, and error analysis.

## Project Overview

The objective of this project is to build a CNN capable of recognizing handwritten digits from **0 to 9**.

Rather than relying on a high-level dataset loader, the MNIST files are downloaded from Kaggle and the original IDX binary files are manually parsed using Python's `struct` module and NumPy.

The project then applies preprocessing and trains a CNN using TensorFlow/Keras.

## Dataset

The project uses the **MNIST Dataset** available through Kaggle.

Dataset source:

https://www.kaggle.com/datasets/hojjatk/mnist-dataset

The dataset contains:

| Split    | Images | Image Size |
| -------- | -----: | ---------- |
| Training | 60,000 | 28 × 28    |
| Testing  | 10,000 | 28 × 28    |

Each image represents one handwritten digit from **0 to 9**.

### Class Distribution

The training set contains all ten digit classes with the following sample counts:

| Digit | Samples |
| ----: | ------: |
|     0 |   5,923 |
|     1 |   6,742 |
|     2 |   5,958 |
|     3 |   6,131 |
|     4 |   5,842 |
|     5 |   5,421 |
|     6 |   5,918 |
|     7 |   6,265 |
|     8 |   5,851 |
|     9 |   5,949 |

The class distribution is reasonably balanced, with a maximum-to-minimum class count ratio of approximately **1.24**.

## Project Workflow

```text
MNIST Dataset
      ↓
Download from Kaggle
      ↓
Extract IDX Files
      ↓
Manual Binary File Parsing
      ↓
Dataset Validation
      ↓
Pixel Distribution Analysis
      ↓
Image Normalization
      ↓
Reshape to (28, 28, 1)
      ↓
CNN Model Construction
      ↓
Model Training
      ↓
Test Evaluation
      ↓
Confusion Matrix
      ↓
Classification Report
      ↓
Misclassification Analysis
```

## 1. Dataset Download and Extraction

The dataset is downloaded from Kaggle using the Kaggle API.

The downloaded ZIP file is extracted, and the MNIST IDX files are inspected to verify the extracted dataset structure.

The files include:

* Training images
* Training labels
* Test images
* Test labels

## 2. Manual MNIST IDX File Loading

Instead of using a pre-built MNIST loader, custom Python functions are implemented to read the IDX binary format.

Two functions are used:

```text
load_idx_images()
load_idx_labels()
```

The image loader reads the binary header to obtain:

* Number of images
* Number of rows
* Number of columns

The label loader reads:

* Number of labels
* Label values

NumPy is then used to convert the binary data into arrays.

## 3. Dataset Validation

Several validation checks are performed before training.

The checks confirm that:

* Training images and labels have matching sample counts
* Test images and labels have matching sample counts
* Image dimensions are 28 × 28
* Labels are within the range 0–9
* Pixel values are within the expected 0–255 range

All implemented validation checks passed successfully.

### Dataset Shapes

```text
Training images: (60000, 28, 28)
Training labels: (60000,)
Testing images:  (10000, 28, 28)
Testing labels:  (10000,)
```

## 4. Pixel Distribution Analysis

The distribution of pixel values in the training images is analyzed before preprocessing.

The original pixel values range from:

```text
0 – 255
```

Approximately **80.88% of all pixels have a value of 0**, reflecting the large background area present in the handwritten digit images.

The notebook also examines different pixel-value ranges and visualizes the overall pixel distribution.

## 5. Image Preprocessing

### Pixel Conversion and Normalization

The image arrays are converted to `float32` and normalized to the range:

```text
[0, 1]
```

The normalized training images have:

```text
Minimum: 0.0
Maximum: 1.0
Mean:    0.1307
```

### Reshaping

The images are reshaped to include a single channel dimension:

```text
Training: (60000, 28, 28, 1)
Testing:  (10000, 28, 28, 1)
```

This format is required by the CNN input layer.

The notebook also verifies that reshaping does not alter the underlying pixel values.

## 6. CNN Architecture

A sequential CNN is implemented using TensorFlow/Keras.

### Architecture

```text
Input: 28 × 28 × 1
        ↓
Conv2D — 32 filters, 3 × 3, ReLU
        ↓
MaxPooling2D — 2 × 2
        ↓
Conv2D — 64 filters, 3 × 3, ReLU
        ↓
MaxPooling2D — 2 × 2
        ↓
Flatten
        ↓
Dense — 128 neurons, ReLU
        ↓
Dense — 10 neurons, Softmax
```

### Layer Details

| Layer        | Configuration                     |
| ------------ | --------------------------------- |
| Input        | 28 × 28 × 1                       |
| Conv2D       | 32 filters, 3 × 3, ReLU           |
| MaxPooling2D | 2 × 2                             |
| Conv2D       | 64 filters, 3 × 3, ReLU           |
| MaxPooling2D | 2 × 2                             |
| Flatten      | Converts feature maps to a vector |
| Dense        | 128 neurons, ReLU                 |
| Output       | 10 neurons, Softmax               |

The output layer contains 10 neurons corresponding to the ten MNIST digit classes.

## 7. Model Training

The model is compiled with:

* Optimizer: **Adam**
* Loss: **Sparse Categorical Cross-Entropy**
* Metric: **Accuracy**

Training configuration:

| Parameter        | Value |
| ---------------- | ----: |
| Epochs           |     5 |
| Batch Size       |   128 |
| Validation Split |   10% |

### Training Progress

| Epoch | Training Accuracy | Validation Accuracy |
| ----: | ----------------: | ------------------: |
|     1 |            93.29% |              98.08% |
|     2 |            98.21% |              98.68% |
|     3 |            98.75% |              98.87% |
|     4 |            99.03% |              98.90% |
|     5 |            99.26% |          **98.92%** |

The training accuracy increased consistently throughout the five epochs.

## 8. Test Performance

The trained CNN was evaluated on the complete 10,000-image test set.

| Metric               |          Result |
| -------------------- | --------------: |
| Test Loss            |      **0.0302** |
| Test Accuracy        |      **99.01%** |
| Error Rate           |       **0.99%** |
| Misclassified Images | **99 / 10,000** |

The model correctly classified approximately **99.01%** of the unseen test images.

## 9. Classification Report

The model achieved strong performance across all ten digit classes.

|                Digit |  Precision |     Recall |   F1-Score |
| -------------------: | ---------: | ---------: | ---------: |
|                    0 |     0.9949 |     0.9969 |     0.9959 |
|                    1 |     0.9956 |     0.9956 |     0.9956 |
|                    2 |     0.9912 |     0.9845 |     0.9878 |
|                    3 |     0.9814 |     0.9950 |     0.9882 |
|                    4 |     0.9919 |     0.9949 |     0.9934 |
|                    5 |     0.9932 |     0.9798 |     0.9865 |
|                    6 |     0.9958 |     0.9906 |     0.9932 |
|                    7 |     0.9902 |     0.9864 |     0.9883 |
|                    8 |     0.9739 |     0.9949 |     0.9843 |
|                    9 |     0.9930 |     0.9812 |     0.9870 |
|    **Macro Average** | **0.9901** | **0.9900** | **0.9900** |
| **Weighted Average** | **0.9902** | **0.9901** | **0.9901** |

## 10. Confusion Matrix

A 10 × 10 confusion matrix is generated to examine predictions for each digit class.

The analysis shows that most predictions lie on the diagonal, indicating correct classification.

Some of the observed confusion includes visually similar handwritten digits, such as:

* 3 → 5
* 2 → 7
* 5 → 3
* 9 → 8
* 7 → 3

## 11. Misclassification Analysis

The notebook identifies all incorrectly classified test images.

Results:

```text
Total test images: 10,000
Misclassified images: 99
Error rate: 0.99%
```

The first 10 misclassified examples are visualized along with:

* True label
* Predicted label
* Prediction confidence

This provides a closer look at the types of handwritten digits that remain challenging for the model.

## Technologies & Libraries

* Python
* NumPy
* TensorFlow
* Keras
* Scikit-learn
* Pandas
* Matplotlib
* Seaborn
* Kaggle API
* Google Colab

## Key Learning Outcomes

This project was developed as hands-on practice to strengthen understanding of:

### Data Processing

* Working with raw binary image datasets
* Reading IDX file formats
* NumPy array manipulation
* Dataset validation
* Pixel-value analysis
* Image normalization
* Image reshaping

### Deep Learning

* Convolutional Neural Networks
* Convolution layers
* Pooling layers
* Feature extraction
* Fully connected layers
* ReLU activation
* Softmax classification
* Adam optimization
* Sparse categorical cross-entropy

### Model Evaluation

* Test-set evaluation
* Classification reports
* Precision
* Recall
* F1-score
* Confusion matrices
* Prediction confidence
* Misclassification analysis

## Repository Structure

```text
mnist-cnn-image-classification/
│
├── mnist-cnn-image-classification.ipynb
├── README.md
└── .gitignore
```

The MNIST dataset is not included in the repository. The notebook downloads the dataset from Kaggle.

## How to Run

### Google Colab

The notebook was developed for Google Colab.

1. Open the notebook in Google Colab.
2. Configure your Kaggle API credentials.
3. Run the cells sequentially.
4. The dataset will be downloaded and extracted automatically.
5. Train and evaluate the CNN.

### Local Environment

Install the required libraries:

```bash
pip install numpy matplotlib tensorflow scikit-learn seaborn pandas kaggle
```

Then open the notebook using Jupyter Notebook or JupyterLab.

## Important Note

The notebook uses the Kaggle API and requires a personal `kaggle.json` credential file.

**Never upload `kaggle.json` or any API credentials to this GitHub repository.**

## Future Improvements

Possible extensions include:

* Data augmentation
* Dropout and regularization
* Batch normalization
* Learning-rate scheduling
* Early stopping
* Hyperparameter tuning
* Comparing different CNN architectures
* Testing transfer learning approaches
* Visualizing learned convolutional features
* Building a simple digit-recognition web application
