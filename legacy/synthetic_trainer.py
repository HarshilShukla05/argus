import numpy as np
import tensorflow as tf
from tensorflow.keras import models, layers
import os

# Hide TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def main():
    print("[INFO] Generating Synthetic Data to bypass camera recording...")
    
    sequence_length = 30
    features_per_frame = 18 # FIXED from 20 to 18 to match our YOLO keypoints
    num_samples = 100 # 50 safe, 50 violent
    
    X = []
    y = []
    
    # Generate 50 "SAFE" sequences (Smooth, slow movements)
    for _ in range(50):
        # Create a smooth sine wave matrix to simulate slow movement
        time_steps = np.linspace(0, 2 * np.pi, sequence_length)
        safe_seq = np.array([np.sin(time_steps) + np.random.normal(0, 0.05, sequence_length) for _ in range(features_per_frame)]).T
        X.append(safe_seq)
        y.append(0) # 0 = SAFE
        
    # Generate 50 "VIOLENCE" sequences (Erratic, fast, high-variance spikes)
    for _ in range(50):
        # Create random, high-amplitude spikes simulating fast strikes
        violent_seq = np.random.normal(0.5, 0.8, (sequence_length, features_per_frame))
        X.append(violent_seq)
        y.append(1) # 1 = VIOLENCE
        
    X_np = np.array(X)
    y_np = np.array(y)
    
    print(f"[INFO] Synthetic Data Generated. Shape: {X_np.shape}")
    print("[INFO] Building LSTM Architecture...")
    
    model = models.Sequential([
        layers.Input(shape=(sequence_length, features_per_frame)),
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(32),
        layers.Dense(16, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    print("[INFO] Training Model...")
    model.fit(X_np, y_np, epochs=15, batch_size=8, validation_split=0.2)
    
    save_path = "argus_weights.weights.h5"
    model.save_weights(save_path)
    print(f"\n[SUCCESS] Synthetic model weights saved to {save_path}!")

if __name__ == "__main__":
    main()
