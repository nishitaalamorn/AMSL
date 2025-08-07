import numpy as np
import os
import random

def noised(signal):
    """Adds Gaussian noise to the signal."""
    SNR = 5
    noise = np.random.randn(*signal.shape)
    noise = noise - np.mean(noise)
    signal_power = np.linalg.norm(signal) ** 2 / signal.size
    noise_variance = signal_power / np.power(10, (SNR / 10))
    noise = (np.sqrt(noise_variance) / np.std(noise)) * noise
    return noise + signal

def negated(signal):
    """Negates the signal."""
    return signal * -1

def opposite_time(signal):
    """Reverses the signal along the time axis."""
    return signal[::-1, :]

def permuted(signal):
    """Randomly permutes the segments of the signal."""
    segment_size = signal.shape[0] // 5
    segments = [signal[i * segment_size:(i + 1) * segment_size] for i in range(5)]
    random.shuffle(segments)
    return np.vstack(segments)

def scale(signal):
    """Scales the signal with a random factor."""
    sc = np.random.normal(loc=1.0, scale=0.1, size=(1, signal.shape[1]))
    return signal * sc

def time_warp(signal):
    """Applies a random time warp to the signal."""
    l = signal.shape[0]
    segments = 10
    warps = np.linspace(0, l, segments + 1).astype('int')
    warped_signal = np.zeros_like(signal)
    
    for feature_idx in range(signal.shape[1]):
        feature_signal = signal[:, feature_idx]
        warped_feature_signal = np.zeros(l)
        
        for i in range(segments):
            start, end = warps[i], warps[i+1]
            length = end - start
            new_length = int(length * np.random.uniform(0.8, 1.2))
            
            new_signal = np.interp(
                np.linspace(0, 1, new_length),
                np.linspace(0, 1, length),
                feature_signal[start:end]
            )
            
            warped_feature_signal[start:end] = new_signal[:length]
        warped_signal[:, feature_idx] = warped_feature_signal
    
    return warped_signal

def transformation(data):
    """Applies all seven transformations to the input data."""
    data_raw = data
    data_no = np.array([noised(x) for x in data])
    data_ne = np.array([negated(x) for x in data])
    data_op = np.array([opposite_time(x) for x in data])
    data_pe = np.array([permuted(x) for x in data])
    data_sc = np.array([scale(x) for x in data])
    data_ti = np.array([time_warp(x) for x in data])
    return data_raw, data_no, data_ne, data_op, data_pe, data_sc, data_ti

if __name__ == '__main__':
    # Load the preprocessed data
    normal_data = np.load("transform_dataset/train_normal.npy")
    abnormal_data = np.load("transform_dataset/test_abnormal.npy")

    # Apply transformations and save the new datasets
    data_raw_n, data_no_n, data_ne_n, data_op_n, data_pe_n, data_sc_n, data_ti_n = transformation(normal_data)
    
    output_dir_train = "transform_dataset/train_dataset"
    if not os.path.exists(output_dir_train):
        os.makedirs(output_dir_train)
    
    np.save(f"{output_dir_train}/data_raw_train.npy", data_raw_n)
    np.save(f"{output_dir_train}/data_no_train.npy", data_no_n)
    np.save(f"{output_dir_train}/data_ne_train.npy", data_ne_n)
    np.save(f"{output_dir_train}/data_op_train.npy", data_op_n)
    np.save(f"{output_dir_train}/data_pe_train.npy", data_pe_n)
    np.save(f"{output_dir_train}/data_sc_train.npy", data_sc_n)
    np.save(f"{output_dir_train}/data_ti_train.npy", data_ti_n)

    data_raw_a, data_no_a, data_ne_a, data_op_a, data_pe_a, data_sc_a, data_ti_a = transformation(abnormal_data)
    
    output_dir_test = "transform_dataset/test_dataset"
    if not os.path.exists(output_dir_test):
        os.makedirs(output_dir_test)
        
    np.save(f"{output_dir_test}/data_raw_abnormal.npy", data_raw_a)
    np.save(f"{output_dir_test}/data_no_abnormal.npy", data_no_a)
    np.save(f"{output_dir_test}/data_ne_abnormal.npy", data_ne_a)
    np.save(f"{output_dir_test}/data_op_abnormal.npy", data_op_a)
    np.save(f"{output_dir_test}/data_pe_abnormal.npy", data_pe_a)
    np.save(f"{output_dir_test}/data_sc_abnormal.npy", data_sc_a)
    np.save(f"{output_dir_test}/data_ti_abnormal.npy", data_ti_a)

    print("Transformed datasets saved successfully.")
