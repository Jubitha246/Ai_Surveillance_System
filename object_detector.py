#!/usr/bin/env python3
"""
Object Detection Module using YOLOv5
Detects people, vehicles, and other objects in video frames
"""

import cv2
import numpy as np
import torch
from ultralytics import YOLO
import time
from typing import List, Dict, Tuple

class ObjectDetector:
    def __init__(self, model_path="yolov5s.pt", confidence_threshold=0.5):
        """
        Initialize the object detector
        
        Args:
            model_path: Path to YOLOv5 model file
            confidence_threshold: Minimum confidence for detections
        """
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        print(f"🔍 Initializing Object Detector on {self.device.upper()}")
        
        try:
            # Load YOLOv5 model
            self.model = YOLO(model_path)
            print(f"✅ YOLOv5 model loaded successfully: {model_path}")
        except Exception as e:
            print(f"❌ Error loading YOLOv5 model: {e}")
            print("🔄 Attempting to download model...")
            try:
                self.model = YOLO('yolov5s.pt')  # Download default model
                print("✅ Default YOLOv5 model downloaded and loaded")
            except Exception as e2:
                print(f"❌ Failed to load model: {e2}")
                self.model = None
        
        # Define relevant classes for surveillance
        self.surveillance_classes = {
            0: 'person',      # Person
            2: 'car',         # Car
            3: 'motorcycle',  # Motorcycle
            5: 'bus',         # Bus
            7: 'truck',       # Truck
            8: 'boat',        # Boat
            16: 'dog',        # Dog
            17: 'horse',      # Horse
            44: 'bottle',     # Bottle
            46: 'wine glass', # Wine glass
            67: 'cell phone', # Cell phone
            73: 'laptop',     # Laptop
            77: 'cell phone'  # Cell phone (alternative)
        }
        
        # Performance tracking
        self.detection_times = []
        self.total_detections = 0
    
    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect objects in a frame
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            List of detection dictionaries with bbox, label, confidence
        """
        if self.model is None:
            return []
        
        start_time = time.time()
        
        try:
            # Run inference
            results = self.model(frame, verbose=False)
            
            detections = []
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Get box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        
                        # Get confidence and class
                        confidence = float(box.conf[0].cpu().numpy())
                        class_id = int(box.cls[0].cpu().numpy())
                        
                        # Filter by confidence threshold
                        if confidence < self.confidence_threshold:
                            continue
                        
                        # Filter by relevant classes
                        if class_id not in self.surveillance_classes:
                            continue
                        
                        # Create detection object
                        detection = {
                            'bbox': [x1, y1, x2, y2],
                            'label': self.surveillance_classes[class_id],
                            'confidence': confidence,
                            'class_id': class_id,
                            'center': [(x1 + x2) / 2, (y1 + y2) / 2]
                        }
                        
                        detections.append(detection)
            
            # Track performance
            detection_time = time.time() - start_time
            self.detection_times.append(detection_time)
            self.total_detections += len(detections)
            
            return detections
            
        except Exception as e:
            print(f"❌ Error during detection: {e}")
            return []
    
    def detect_persons(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect only persons in a frame
        
        Args:
            frame: Input frame
            
        Returns:
            List of person detections
        """
        all_detections = self.detect(frame)
        return [d for d in all_detections if d['label'] == 'person']
    
    def detect_vehicles(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect vehicles in a frame
        
        Args:
            frame: Input frame
            
        Returns:
            List of vehicle detections
        """
        all_detections = self.detect(frame)
        vehicle_labels = ['car', 'motorcycle', 'bus', 'truck']
        return [d for d in all_detections if d['label'] in vehicle_labels]
    
    def get_detection_statistics(self) -> Dict:
        """
        Get detection performance statistics
        
        Returns:
            Dictionary with performance metrics
        """
        if not self.detection_times:
            return {}
        
        avg_time = np.mean(self.detection_times)
        fps = 1.0 / avg_time if avg_time > 0 else 0
        
        return {
            'total_detections': self.total_detections,
            'average_detection_time': avg_time,
            'fps': fps,
            'total_frames_processed': len(self.detection_times)
        }
    
    def draw_detections(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Draw detection bounding boxes on frame
        
        Args:
            frame: Input frame
            detections: List of detections
            
        Returns:
            Frame with drawn detections
        """
        frame_copy = frame.copy()
        
        for detection in detections:
            bbox = detection['bbox']
            label = detection['label']
            confidence = detection['confidence']
            
            # Convert coordinates to integers
            x1, y1, x2, y2 = map(int, bbox)
            
            # Choose color based on class
            if label == 'person':
                color = (0, 255, 0)  # Green for people
            elif label in ['car', 'motorcycle', 'bus', 'truck']:
                color = (255, 0, 0)  # Blue for vehicles
            else:
                color = (0, 0, 255)  # Red for other objects
            
            # Draw bounding box
            cv2.rectangle(frame_copy, (x1, y1), (x2, y2), color, 2)
            
            # Draw label background
            label_text = f"{label}: {confidence:.2f}"
            (label_width, label_height), _ = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            cv2.rectangle(frame_copy, 
                         (x1, y1 - label_height - 10), 
                         (x1 + label_width, y1), 
                         color, -1)
            
            # Draw label text
            cv2.putText(frame_copy, label_text, 
                       (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame_copy
    
    def filter_detections_by_area(self, detections: List[Dict], min_area: float = 1000) -> List[Dict]:
        """
        Filter detections by minimum bounding box area
        
        Args:
            detections: List of detections
            min_area: Minimum area threshold
            
        Returns:
            Filtered list of detections
        """
        filtered = []
        
        for detection in detections:
            bbox = detection['bbox']
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            
            if area >= min_area:
                filtered.append(detection)
        
        return filtered
    
    def get_detection_heatmap(self, frame_shape: Tuple[int, int], detections: List[Dict]) -> np.ndarray:
        """
        Generate a heatmap of detection locations
        
        Args:
            frame_shape: Shape of the frame (height, width)
            detections: List of detections
            
        Returns:
            Heatmap as numpy array
        """
        heatmap = np.zeros(frame_shape[:2], dtype=np.float32)
        
        for detection in detections:
            center = detection['center']
            x, y = int(center[0]), int(center[1])
            
            # Add Gaussian blob at detection center
            y_coords, x_coords = np.ogrid[:frame_shape[0], :frame_shape[1]]
            sigma = 30  # Blob size
            
            # Create 2D Gaussian
            gaussian = np.exp(-((x_coords - x)**2 + (y_coords - y)**2) / (2 * sigma**2))
            heatmap += gaussian * detection['confidence']
        
        # Normalize heatmap
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()
        
        return heatmap
    
    def cleanup(self):
        """Clean up resources"""
        if self.model is not None:
            del self.model
            self.model = None
        print("🧹 Object detector cleaned up")

# Example usage and testing
if __name__ == "__main__":
    # Test the detector
    detector = ObjectDetector()
    
    # Create a test frame
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Test detection
    detections = detector.detect(test_frame)
    print(f"Test detections: {len(detections)}")
    
    # Test statistics
    stats = detector.get_detection_statistics()
    print(f"Detection stats: {stats}")
    
    # Cleanup
    detector.cleanup()
