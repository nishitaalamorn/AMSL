import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import csv
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def evaluate_model():
    """
    Evaluates the model's performance using saved loss data, calculates metrics,
    and generates plots.
    """
    model_path = 'models/'
    
    if not os.path.exists(model_path):
        print(f"Error: The directory '{model_path}' does not exist.")
        return

    print("--- Loading and analyzing loss data ---")
    
    try:
        # Load the normal training loss to set the threshold
        with open(model_path + 'train_normal_loss_sum_mse.csv', 'r') as file:
            train_normal_loss = [float(row[0]) for row in csv.reader(file)]
        train_normal_loss_arr = np.array(train_normal_loss)
        
        # Set the anomaly detection threshold
        threshold = np.percentile(train_normal_loss_arr, 98)

        # Load normal test loss data
        with open(model_path + 'normal_loss_sum_mse.csv', 'r') as file:
            normal_loss = [float(row[0]) for row in csv.reader(file)]
        normal_loss_arr = np.array(normal_loss)

        # Load abnormal test loss data
        with open(model_path + 'abnormal_loss_sum_mse.csv', 'r') as file:
            abnormal_loss = [float(row[0]) for row in csv.reader(file)]
        abnormal_loss_arr = np.array(abnormal_loss)

        # Classify data points based on the threshold
        normal_predictions = (normal_loss_arr >= threshold).astype(int)
        abnormal_predictions = (abnormal_loss_arr >= threshold).astype(int)

        # Create true labels
        normal_true_labels = np.zeros_like(normal_predictions)
        abnormal_true_labels = np.ones_like(abnormal_predictions)

        # Combine results
        all_predictions = np.concatenate([normal_predictions, abnormal_predictions])
        all_true_labels = np.concatenate([normal_true_labels, abnormal_true_labels])
        
        # Calculate evaluation metrics
        accuracy = accuracy_score(all_true_labels, all_predictions)
        precision = precision_score(all_true_labels, all_predictions)
        recall = recall_score(all_true_labels, all_predictions)
        f1 = f1_score(all_true_labels, all_predictions)

        print("\n--- Model Performance Metrics ---")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")

        # --- Plotting the Confusion Matrix ---
        cm = confusion_matrix(all_true_labels, all_predictions)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Normal', 'Abnormal'], yticklabels=['Normal', 'Abnormal'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig('confusion_matrix.png')
        plt.show()

        # --- Plotting the Loss Distribution ---
        plt.figure(figsize=(12, 7))
        plt.hist(normal_loss_arr, bins=50, alpha=0.6, label='Normal Losses', color='blue')
        plt.hist(abnormal_loss_arr, bins=50, alpha=0.6, label='Abnormal Losses', color='red')
        plt.axvline(x=threshold, color='green', linestyle='--', linewidth=2, label=f'Threshold (98th percentile)')
        plt.title('Distribution of Losses for Normal vs. Abnormal Data', fontsize=16)
        plt.xlabel('Mean Squared Error (MSE) Loss', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.legend()
        plt.grid(True)
        plt.savefig('loss_distribution.png')
        plt.show()

        print("\nPlots generated successfully. Look for 'confusion_matrix.png' and 'loss_distribution.png'.")

    except FileNotFoundError as e:
        print(f"Error: A required loss file was not found. Please ensure the training step was executed successfully. Missing file: {e}")

if __name__ == '__main__':
    evaluate_model()
