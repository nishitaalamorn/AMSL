import pandas as pd
import numpy as np
import os
import re

def read_data(path: str, label: int, drop_na: bool = True):
    """
    Reads a CSV file, handles missing values, sorts by timestamp,
    resets the index, and assigns a class label.
    
    Args:
        path (str): The path to the CSV file.
        label (int): The class label to assign (e.g., 0 for normal, 1 for abnormal).
        drop_na (bool): If True, drops rows with missing values.
        
    Returns:
        pd.DataFrame: The processed DataFrame.
    """
    df = pd.read_csv(path)
    if drop_na:
        df = df.dropna(axis=0)
    df = df.sort_values(by="_time")
    df = df.reset_index(drop=True)
    df["class"] = [label] * df.shape[0]
    return df

def create_windowed_dataframe(data: pd.DataFrame, window_size: int):
    """
    Converts a time-series DataFrame into a windowed DataFrame.
    Each row in the new DataFrame represents a single time window.
    
    Args:
        data (pd.DataFrame): The input time-series DataFrame.
        window_size (int): The size of each window.
        
    Returns:
        pd.DataFrame: A DataFrame where each row is a window of the original data.
    """
    feature_columns = [col for col in data.columns if col != 'class']
    num_windows = data.shape[0] // window_size
    new_rows = []
    for i in range(num_windows):
        start_idx = i * window_size
        end_idx = start_idx + window_size
        window = data.iloc[start_idx:end_idx]
        new_row = {}
        for col in feature_columns:
            new_row[col] = window[col].values
        new_row['class'] = window['class'].iloc[0]
        new_rows.append(new_row)
    new_df = pd.DataFrame(new_rows)
    return new_df

def donatoni_dataset_generator(path: str, context: int, is_train: bool = False):
    """
    Generates a dataset from the Donatoni files by reading, concatenating,
    and windowing the data.
    
    Args:
        path (str): The directory containing the dataset files.
        context (int): The window size.
        is_train (bool): A flag to determine if the data is for training.
        
    Returns:
        tuple: A tuple containing the feature data (X) and labels (y).
    """
    selected_columns = ['ampere_A', 'ampere_C', 'ampere_X', 'ampere_Y', 'ampere_Z', 'main_ampere', 'main_rpm',
                        'pos_A', 'pos_C', 'pos_X', 'pos_Y', 'pos_Z', 'speed_A', 'speed_C', 'speed_DAC_A',
                        'speed_DAC_C', 'speed_DAC_X', 'speed_DAC_Y', 'speed_DAC_Z', 'speed_X', 'speed_Y',
                        'speed_Z', 'tool_ampere', 'tool_rpm', 'class']

    if not is_train:
        selected_columns.append('_time')

    dataset = pd.DataFrame()
    filenames = os.listdir(path)
    normal_file_pattern = re.compile(r"^normal\d+\.csv$")
    normal_files = [f for f in filenames if normal_file_pattern.match(f)]
    anomaly_files = [f for f in filenames if not normal_file_pattern.match(f)]

    for file in normal_files:
        file_path = os.path.join(path, file)
        df = read_data(file_path, label=0, drop_na=True)
        dataset = pd.concat([dataset, df], ignore_index=True)

    for file in anomaly_files:
        file_path = os.path.join(path, file)
        df = read_data(file_path, label=1, drop_na=True)
        dataset = pd.concat([dataset, df], ignore_index=True)

    windowed_df = create_windowed_dataframe(dataset, window_size=context)
    X = np.stack(windowed_df[[c for c in selected_columns if c != 'class' and c != '_time']].apply(lambda x: np.stack(x.values), axis=1))
    y = windowed_df['class'].values
    
    return X, y
