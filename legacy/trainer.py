import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import models, layers
import time
from ultralytics import YOLO
import os

# Hide TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

class ArgusTrainer:
    def __init__(self):
        print("[INFO] Loading Vision Model for Data Collection...")
        self.yolo = YOLO('yolo11n-pose.pt')
        self.sequence_length = 30
        self.features_per_frame = 20 # 10 keypoints * 2 (X,Y)
        self.target_indices = [0, 5, 6, 7, 8, 9, 10, 11, 12] 
        
    def extract_features(self, frame):
        results = self.yolo(frame, conf=0.5, verbose=False)
        features = []
        if results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
            keypoints = results[0].keypoints.xy[0].tolist()
            if len(keypoints) >= max(self.target_indices):
                for idx in self.target_indices:
                    features.extend([keypoints[idx][0], keypoints[idx][1]])
                return features
        return None

    def collect_data(self, class_name, num_sequences=50):
        cap = cv2.VideoCapture(0)
        print(f"\n[GET READY] Recording {class_name} actions in 5 seconds...")
        for i in range(5, 0, -1):
            print(i, "...")
            time.sleep(1)
            
        print(f"[ACTION] Recording {num_sequences} sequences of {class_name}...")
        
        sequences = []
        labels = []
        current_sequence = []
        
        while len(sequences) < num_sequences:
            success, frame = cap.read()
            if not success: continue
            
            features = self.extract_features(frame)
            
            if features:
                current_sequence.append(features)
                
                # Visual feedback
                cv2.putText(frame, f"Recording: {class_name}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.putText(frame, f"Sequences Collected: {len(sequences)}/{num_sequences}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                if len(current_sequence) == self.sequence_length:
                    sequences.append(current_sequence)
                    labels.append(1 if class_name == "VIOLENCE" else 0)
                    current_sequence = [] # Reset for next sequence
                    print(f"Collected sequence {len(sequences)}/{num_sequences}")
                    
            cv2.imshow("Argus Training Data Collector", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
            
        cap.release()
        cv2.destroyAllWindows()
        return sequences, labels

    def train_model(self, X, y):
        print("\n[INFO] Building LSTM Architecture...")
        model = models.Sequential([
            layers.Input(shape=(self.sequence_length, self.features_per_frame)),
            layers.LSTM(64, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(32),
            layers.Dense(16, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        
        print("[INFO] Training Model... (This will be fast)")
        # Convert lists to numpy arrays for TensorFlow
        X_np = np.array(X)
        y_np = np.array(y)
        
        # Train the model
        model.fit(X_np, y_np, epochs=15, batch_size=8, validation_split=0.2)
        
        # Save the weights
        save_path = "argus_weights.weights.h5"
        model.save_weights(save_path)
        print(f"\n[SUCCESS] Custom model weights saved to {save_path}!")

if __name__ == "__main__":
    trainer = ArgusTrainer()
    
    # 1. Collect SAFE data
    safe_X, safe_y = trainer.collect_data("SAFE", num_sequences=50)
    
    # 2. Collect VIOLENCE data
    violent_X, violent_y = trainer.collect_data("VIOLENCE", num_sequences=50)
    
    # 3. Combine and Train
    all_X = safe_X + violent_X
    all_y = safe_y + violent_y
    
    if len(all_X) > 0:
        trainer.train_model(all_X, all_y)
    else:
        print("[ERROR] No data collected.")
