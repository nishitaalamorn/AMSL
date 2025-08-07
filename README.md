Adaptive Memory Networks with Self-supervised Learning for Unsupervised Anomaly Detection (AMSL)
This repository contains the code implementation for the paper: "Adaptive Memory Networks with Self-supervised Learning for Unsupervised Anomaly Detection (TKDE 2021)".

The project demonstrates an unsupervised anomaly detection approach using a self-supervised learning task. The model is trained to recognize various data transformations, and anomalies are then identified by their high reconstruction loss, as they do not conform to the learned normal patterns.

🚀 Installation
Requirements
To run this code, you'll need the following dependencies. It's recommended to set up a virtual environment.

Python >= 3.6

TensorFlow >= 2.0

Keras

NumPy

Pandas

Scikit-learn

Matplotlib

Seaborn

You can install the required packages using pip:

pip install tensorflow pandas scikit-learn numpy matplotlib seaborn

🛠️ Usage
This project uses the Donatoni dataset as a demo example. The workflow is split into three main stages: data preparation, model training, and evaluation.

1. Data Preparation
First, you need to preprocess the raw data and apply the self-supervised transformations. The donatoni_utils.py and transformation.py scripts handle this process. The donatoni_utils.py script reads the raw CSV files, creates windowed dataframes, and labels the data. The transformation.py script then applies a variety of self-supervised transformations to the normal data, such as noised, negated, and time_warped.

Run the following command to generate the transformed datasets, which will be saved in the transform_dataset/ directory.

python transformation.py

2. Training the Model
The train.py script is responsible for building and training the self-supervised model. The model's architecture is a Convolutional Neural Network (CNN) designed to classify the different data transformations. The training is conducted exclusively on the normal data.

To train the model, use the train.py script:

python train.py --epochs 100 --transformation 7 --input_dim_x 125 --input_dim_y 45

The script will save the trained model and the loss values for both normal and abnormal data.

3. Evaluation
The evaluate.py script is used to assess the model's performance on the test data. It loads the loss values, calculates an anomaly detection threshold based on the normal data's loss distribution, and then classifies the test data.

The script provides a comprehensive evaluation, including key metrics and visualizations:

Accuracy: The overall correctness of the model's predictions.

Precision: The proportion of true positive predictions among all positive predictions.

Recall: The proportion of true positives correctly identified by the model.

F1-Score: The harmonic mean of precision and recall.

Loss Distribution Plot: A visualization of how normal and abnormal data losses are distributed.

Confusion Matrix: A table showing the number of correct and incorrect predictions.

Run the evaluation script to see the results:

python evaluate.py

Example Performance Metrics
The following metrics were achieved during a sample run of the model:

Metric

Value

Accuracy

0.9625

Precision

0.0789

Recall

0.0859

F1-Score

0.0823

📁 Repository Structure
.
├── Dataset
│   ├── train
│   └── test
├── Utility
│   ├── donatoni_utils.py
│   ├── evaluate.py
│   ├── preprocessing.py
│   ├── transformation.py
│   └── train.py
├── README.md
