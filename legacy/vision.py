import cv2
import numpy as np
from collections import deque
from ultralytics import YOLO
import time
import random
import os

# Hide TensorFlow GPU warnings for cleaner terminal output
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
import tensorflow as tf
from tensorflow.keras import models, layers

# ==========================================
# 1. THE POSE EXTRACTOR (Spatial)
# ==========================================
class PoseExtractor:
    def __init__(self, model_path='yolo11n-pose.pt'):
        self.model = YOLO(model_path)
    
    def extract_keypoints(self, frame):
        """Returns the raw YOLO results and a flattened list of keypoints."""
        results = self.model(frame, conf=0.5, verbose=False)
        
        # 9 points * 2 (X,Y) = 18 features per frame.
        target_indices = [0, 5, 6, 7, 8, 9, 10, 11, 12] 
        features = []
        
        if results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
            keypoints = results[0].keypoints.xy[0].tolist()
            if len(keypoints) >= max(target_indices):
                for idx in target_indices:
                    features.extend([keypoints[idx][0], keypoints[idx][1]])
                return results, features
        return results, None

# ==========================================
# 2. THE SEQUENCE BUFFER (Temporal Memory)
# ==========================================
class SequenceBuffer:
    def __init__(self, sequence_length=30):
        self.sequence_length = sequence_length
        self.buffer = deque(maxlen=sequence_length)
        
    def add_frame_data(self, features):
        self.buffer.append(features)
        
    def is_ready(self):
        return len(self.buffer) == self.sequence_length
        
    def get_sequence_array(self):
        # Shape for TensorFlow: (1, 30, 18)
        return np.expand_dims(np.array(self.buffer), axis=0)

# ==========================================
# 3. THE VIOLENCE CLASSIFIER (The Real TF Brain)
# ==========================================
class ViolenceClassifier:
    def __init__(self, model_weights_path="argus_weights.weights.h5"):
        print("[INFO] Initializing Real TensorFlow LSTM Architecture...")
        
        # Input shape: (30 frames, 18 keypoint features)
        self.model = models.Sequential([
            layers.Input(shape=(30, 18)),
            layers.LSTM(64, return_sequences=True),
            layers.Dropout(0.2), 
            layers.LSTM(32),
            layers.Dense(16, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        
        if os.path.exists(model_weights_path):
            try:
                self.model.load_weights(model_weights_path)
                print(f"[SUCCESS] Loaded pre-trained weights from {model_weights_path}")
            except Exception as e:
                print(f"[ERROR] Could not load weights: {e}")
        else:
            print(f"[WARNING] {model_weights_path} not found. Model using random weights.")
            
    def predict(self, np_sequence):
        """Expects shape (1, 30, 18)"""
        # verbose=0 stops TF from printing a progress bar on every frame
        prediction = self.model.predict(np_sequence, verbose=0)
        probability = float(prediction[0][0])
        return probability

# ==========================================
# 4. THE ARGUS ENGINE (Orchestrator)
# ==========================================
class ArgusEngine:
    def __init__(self):
        self.pose_extractor = PoseExtractor()
        self.sequence_buffer = SequenceBuffer(sequence_length=30)
        self.classifier = ViolenceClassifier()
        self.cap = cv2.VideoCapture(0)
        
    def run(self):
        prev_time = 0
        
        while True:
            success, frame = self.cap.read()
            if not success: break
            
            results, features = self.pose_extractor.extract_keypoints(frame)
            annotated_frame = results[0].plot()
            
            if features:
                self.sequence_buffer.add_frame_data(features)
                
                if self.sequence_buffer.is_ready():
                    sequence_data = self.sequence_buffer.get_sequence_array()
                    
                    # Real TensorFlow Prediction
                    fight_prob = self.classifier.predict(sequence_data)
                    
                    color = (0, 255, 0) # Green
                    status_text = "SAFE"
                    
                    if fight_prob > 0.80:
                        color = (0, 0, 255) # Red
                        status_text = "VIOLENCE DETECTED!"
                        cv2.rectangle(annotated_frame, (0,0), (annotated_frame.shape[1], annotated_frame.shape[0]), color, 10)
                    
                    cv2.putText(annotated_frame, f"AI Probability: {fight_prob:.2f} - {status_text}", 
                                (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            current_time = time.time()
            fps = 1 / (current_time - prev_time)
            prev_time = current_time

            cv2.putText(annotated_frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(annotated_frame, "PROJECT ARGUS - MODULAR AI", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow("Argus Vision System", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break

        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = ArgusEngine()
    app.run()
