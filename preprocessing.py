import numpy as np
import pandas as pd
from sklearn import preprocessing
import os
import donatoni_utils as utils # Assuming donatoni_utils.py is in the same directory

# The context size for the time-series windows
CONTEXT_SIZE = 125 
DATASET_PATH = 'Dataset'

def preprocess_and_save():
    """
    Loads normal and abnormal data, scales it, and saves it to .npy files.
    """
    print("Loading Donatoni dataset...")
    
    # Load normal training data and abnormal testing data
    normal_data, _ = utils.donatoni_dataset_generator(f"{DATASET_PATH}/train", context=CONTEXT_SIZE, is_train=True)
    abnormal_data, _ = utils.donatoni_dataset_generator(f"{DATASET_PATH}/test", context=CONTEXT_SIZE, is_train=False)

    print(f"Normal data shape: {normal_data.shape}")
    print(f"Abnormal data shape: {abnormal_data.shape}")

    # Initialize a scaler and scale the data
    scaler = preprocessing.MinMaxScaler()
    normal_data_scaled = scaler.fit_transform(normal_data.reshape(-1, normal_data.shape[-1])).reshape(normal_data.shape)
    abnormal_data_scaled = scaler.transform(abnormal_data.reshape(-1, abnormal_data.shape[-1])).reshape(abnormal_data.shape)

    # Create directories for saving the processed data
    output_dir = "transform_dataset"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Save the processed data
    np.save(f"{output_dir}/train_normal.npy", normal_data_scaled)
    np.save(f"{output_dir}/test_abnormal.npy", abnormal_data_scaled)
    
    print("\nPreprocessed normal and abnormal data saved successfully to transform_dataset/.")

if __name__ == '__main__':
    preprocess_and_save()
