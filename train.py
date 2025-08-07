import tensorflow as tf
from tensorflow import keras
from keras import layers, models, optimizers
import numpy as np
import os
import argparse
import csv

# Suppress TensorFlow GPU warnings if running on CPU
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

def build_model(input_shape, num_transformations):
    """
    Builds a simple Convolutional Neural Network (CNN) model for
    classifying data transformations.
    
    Args:
        input_shape (tuple): The shape of the input data (time steps, features).
        num_transformations (int): The number of transformation classes.
        
    Returns:
        keras.Model: The compiled Keras model.
    """
    model_input = layers.Input(shape=input_shape)
    
    x = layers.Conv1D(filters=64, kernel_size=5, activation='relu')(model_input)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Flatten()(x)
    
    x = layers.Dense(128, activation='relu')(x)
    
    model_output = layers.Dense(num_transformations, activation='softmax')(x)
    
    model = models.Model(inputs=model_input, outputs=model_output)
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

def load_data(path, num_transformations):
    """
    Loads all transformed training data from the specified path and creates labels.
    """
    data_files = [f"data_raw_train.npy", f"data_no_train.npy", f"data_ne_train.npy", 
                  f"data_op_train.npy", f"data_pe_train.npy", f"data_sc_train.npy", 
                  f"data_ti_train.npy"]
    
    all_data = []
    all_labels = []

    for i, file in enumerate(data_files):
        data = np.load(os.path.join(path, file))
        all_data.append(data)
        all_labels.append(np.full(data.shape[0], i))
        
    X_train = np.vstack(all_data)
    y_train = np.hstack(all_labels)
    
    return X_train, y_train

def train_model():
    """
    Main function to train the model, save it, and record loss values.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs to train for")
    parser.add_argument("--transformation", type=int, default=7, help="Number of transformations")
    parser.add_argument("--input_dim_x", type=int, default=125, help="Input dimension X (time steps)")
    parser.add_argument("--input_dim_y", type=int, default=24, help="Input dimension Y (features)")
    args = parser.parse_args()

    # Create directories for saving models and loss files
    model_path = 'models'
    if not os.path.exists(model_path):
        os.makedirs(model_path)
    
    X_train, y_train = load_data('transform_dataset/train_dataset', args.transformation)
    
    # Reshape the data to fit the Conv1D layer
    input_shape = (args.input_dim_x, args.input_dim_y)
    X_train = X_train.reshape(-1, *input_shape)
    
    model = build_model(input_shape, args.transformation)
    model.summary()

    print("\n--- Training model ---")
    history = model.fit(X_train, y_train, epochs=args.epochs, batch_size=64, validation_split=0.1)

    # Save the trained model
    model.save(f'{model_path}/anomaly_detector_model.keras')

    # Load test data to compute and save losses
    print("\n--- Calculating and saving losses ---")
    
    # Normal data losses
    normal_data = np.load("transform_dataset/train_normal.npy")
    normal_data = normal_data.reshape(-1, *input_shape)
    normal_loss = model.predict(normal_data)
    normal_mse_loss = np.mean(np.square(normal_data - model.predict(normal_data)), axis=(1, 2))
    
    # Abnormal data losses
    abnormal_data = np.load("transform_dataset/test_abnormal.npy")
    abnormal_data = abnormal_data.reshape(-1, *input_shape)
    abnormal_loss = model.predict(abnormal_data)
    abnormal_mse_loss = np.mean(np.square(abnormal_data - model.predict(abnormal_data)), axis=(1, 2))
    
    with open(f'{model_path}/normal_loss_sum_mse.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(normal_mse_loss.reshape(-1, 1))

    with open(f'{model_path}/abnormal_loss_sum_mse.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(abnormal_mse_loss.reshape(-1, 1))
        
    print("Training complete. Model and loss files saved.")

if __name__ == '__main__':
    train_model()
