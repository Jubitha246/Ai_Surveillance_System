#!/usr/bin/env python3
"""
Anomaly Detection Module
Detects suspicious activities like loitering, unusual movements, and object abandonment
"""

import cv2
import numpy as np
import time
from typing import List, Dict, Tuple
from collections import deque, defaultdict
import math

class AnomalyDetector:
    def __init__(self, config=None):
        """
        Initialize the anomaly detector
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Detection parameters
        self.loitering_threshold = self.config.get('loitering_threshold', 5.0)  # seconds
        self.movement_threshold = self.config.get('movement_threshold', 50)  # pixels
        self.abandonment_threshold = self.config.get('abandonment_threshold', 10.0)  # seconds
        
        # Tracking variables
        self.person_tracks = defaultdict(list)  # Track person movements
        self.object_tracks = defaultdict(list)  # Track object positions
        self.abandoned_objects = {}  # Track abandoned objects
        self.anomaly_history = []  # History of detected anomalies
        
        # Performance tracking
        self.detection_times = []
        
        print("🚨 Anomaly Detector Initialized!")
        print(f"Loitering threshold: {self.loitering_threshold}s")
        print(f"Movement threshold: {self.movement_threshold}px")
        print(f"Abandonment threshold: {self.abandonment_threshold}s")
    
    def detect_anomalies(self, frame: np.ndarray, detections: List[Dict], frame_number: int) -> List[Dict]:
        """
        Detect all types of anomalies in a frame
        
        Args:
            frame: Input frame
            detections: Object detections from YOLOv5
            frame_number: Current frame number
            
        Returns:
            List of detected anomalies
        """
        start_time = time.time()
        anomalies = []
        
        # Update tracking
        self.update_tracking(detections, frame_number)
        
        # Detect loitering
        loitering_anomalies = self.detect_loitering(frame_number)
        anomalies.extend(loitering_anomalies)
        
        # Detect unusual movements
        movement_anomalies = self.detect_unusual_movements(frame_number)
        anomalies.extend(movement_anomalies)
        
        # Detect object abandonment
        abandonment_anomalies = self.detect_object_abandonment(frame_number)
        anomalies.extend(abandonment_anomalies)
        
        # Detect crowd formation
        crowd_anomalies = self.detect_crowd_formation(detections, frame_number)
        anomalies.extend(crowd_anomalies)
        
        # Detect suspicious objects
        suspicious_object_anomalies = self.detect_suspicious_objects(detections, frame_number)
        anomalies.extend(suspicious_object_anomalies)
        
        # Track performance
        detection_time = time.time() - start_time
        self.detection_times.append(detection_time)
        
        # Add to history
        if anomalies:
            self.anomaly_history.extend(anomalies)
        
        return anomalies
    
    def update_tracking(self, detections: List[Dict], frame_number: int):
        """Update tracking for people and objects"""
        current_time = time.time()
        
        # Update person tracking
        for detection in detections:
            if detection['label'] == 'person':
                person_id = self.get_person_id(detection)
                
                track_data = {
                    'frame': frame_number,
                    'timestamp': current_time,
                    'bbox': detection['bbox'],
                    'center': detection['center'],
                    'confidence': detection['confidence']
                }
                
                self.person_tracks[person_id].append(track_data)
                
                # Keep only recent tracks (last 100 frames)
                if len(self.person_tracks[person_id]) > 100:
                    self.person_tracks[person_id] = self.person_tracks[person_id][-100:]
        
        # Update object tracking (non-person objects)
        for detection in detections:
            if detection['label'] != 'person':
                object_id = self.get_object_id(detection)
                
                track_data = {
                    'frame': frame_number,
                    'timestamp': current_time,
                    'bbox': detection['bbox'],
                    'center': detection['center'],
                    'label': detection['label'],
                    'confidence': detection['confidence']
                }
                
                self.object_tracks[object_id].append(track_data)
                
                # Keep only recent tracks
                if len(self.object_tracks[object_id]) > 50:
                    self.object_tracks[object_id] = self.object_tracks[object_id][-50:]
    
    def get_person_id(self, detection: Dict) -> str:
        """Generate a unique ID for a person based on position and appearance"""
        center = detection['center']
        bbox = detection['bbox']
        
        # More sophisticated ID based on position, size, and confidence
        # This helps maintain consistent tracking across frames
        x, y = center
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        confidence = detection['confidence']
        
        # Create ID based on position grid, size, and confidence
        grid_x = int(x / 100)  # Larger grid cells for better tracking
        grid_y = int(y / 100)
        size_category = int((width + height) / 50)  # Size-based category
        
        return f"person_{grid_x}_{grid_y}_{size_category}_{int(confidence*100)}"
    
    def get_object_id(self, detection: Dict) -> str:
        """Generate a unique ID for an object"""
        center = detection['center']
        label = detection['label']
        bbox = detection['bbox']
        
        # More sophisticated object tracking
        x, y = center
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        
        grid_x = int(x / 100)
        grid_y = int(y / 100)
        size_category = int((width + height) / 30)
        
        return f"{label}_{grid_x}_{grid_y}_{size_category}"
    
    def detect_loitering(self, frame_number: int) -> List[Dict]:
        """Detect people loitering in the same area"""
        anomalies = []
        current_time = time.time()
        
        for person_id, tracks in self.person_tracks.items():
            if len(tracks) < 5:  # Reduced minimum tracks for faster detection
                continue
            
            # Calculate time spent in area
            time_spent = tracks[-1]['timestamp'] - tracks[0]['timestamp']
            
            if time_spent > self.loitering_threshold:
                # Calculate area covered
                centers = [track['center'] for track in tracks]
                area_covered = self.calculate_area_covered(centers)
                
                # Calculate movement density (pixels per second)
                movement_density = area_covered / time_spent
                
                # Enhanced loitering detection with multiple criteria
                is_loitering = False
                loitering_reason = ""
                
                # Criterion 1: Very small area covered
                if area_covered < self.movement_threshold * 1.5:
                    is_loitering = True
                    loitering_reason = f"Minimal movement: {area_covered:.1f} pixels"
                
                # Criterion 2: Low movement density
                elif movement_density < 20:  # Less than 20 pixels per second
                    is_loitering = True
                    loitering_reason = f"Low movement density: {movement_density:.1f} px/s"
                
                # Criterion 3: Stationary for extended period
                elif time_spent > self.loitering_threshold * 2 and area_covered < self.movement_threshold * 3:
                    is_loitering = True
                    loitering_reason = f"Extended stationary period: {time_spent:.1f}s"
                
                if is_loitering:
                    # Determine severity based on duration and movement
                    severity = 'high' if time_spent > self.loitering_threshold * 3 else 'medium'
                    
                    anomaly = {
                        'type': 'loitering',
                        'severity': severity,
                        'person_id': person_id,
                        'duration': time_spent,
                        'area_covered': area_covered,
                        'movement_density': movement_density,
                        'frame': frame_number,
                        'timestamp': current_time,
                        'description': f'Person loitering: {loitering_reason}',
                        'details': {
                            'time_spent': time_spent,
                            'area_covered': area_covered,
                            'movement_density': movement_density,
                            'track_count': len(tracks)
                        }
                    }
                    anomalies.append(anomaly)
        
        return anomalies
    
    def detect_unusual_movements(self, frame_number: int) -> List[Dict]:
        """Detect unusual or suspicious movements"""
        anomalies = []
        current_time = time.time()
        
        for person_id, tracks in self.person_tracks.items():
            if len(tracks) < 5:
                continue
            
            # Calculate movement patterns
            movements = []
            for i in range(1, len(tracks)):
                prev_center = tracks[i-1]['center']
                curr_center = tracks[i]['center']
                
                distance = math.sqrt((curr_center[0] - prev_center[0])**2 + 
                                   (curr_center[1] - prev_center[1])**2)
                movements.append(distance)
            
            if movements:
                avg_movement = np.mean(movements)
                max_movement = max(movements)
                
                # Detect sudden movements (potential running, fighting)
                if max_movement > self.movement_threshold * 3:
                    anomaly = {
                        'type': 'sudden_movement',
                        'severity': 'high',
                        'person_id': person_id,
                        'movement_distance': max_movement,
                        'frame': frame_number,
                        'timestamp': current_time,
                        'description': f'Sudden movement detected: {max_movement:.1f}px'
                    }
                    anomalies.append(anomaly)
                
                # Detect erratic movement patterns
                movement_variance = np.var(movements)
                if movement_variance > self.movement_threshold * 2:
                    anomaly = {
                        'type': 'erratic_movement',
                        'severity': 'medium',
                        'person_id': person_id,
                        'movement_variance': movement_variance,
                        'frame': frame_number,
                        'timestamp': current_time,
                        'description': f'Erratic movement pattern detected'
                    }
                    anomalies.append(anomaly)
        
        return anomalies
    
    def detect_object_abandonment(self, frame_number: int) -> List[Dict]:
        """Detect abandoned objects"""
        anomalies = []
        current_time = time.time()
        
        for object_id, tracks in self.object_tracks.items():
            if len(tracks) < 3:
                continue
            
            # Check if object has been stationary
            recent_tracks = tracks[-10:]  # Last 10 tracks
            if len(recent_tracks) >= 3:
                centers = [track['center'] for track in recent_tracks]
                area_covered = self.calculate_area_covered(centers)
                
                # If object hasn't moved much
                if area_covered < self.movement_threshold:
                    time_stationary = recent_tracks[-1]['timestamp'] - recent_tracks[0]['timestamp']
                    
                    if time_stationary > self.abandonment_threshold:
                        # Check if this is a new abandoned object
                        if object_id not in self.abandoned_objects:
                            self.abandoned_objects[object_id] = {
                                'first_detected': recent_tracks[0]['timestamp'],
                                'label': recent_tracks[0]['label'],
                                'position': recent_tracks[0]['center']
                            }
                            
                            anomaly = {
                                'type': 'object_abandonment',
                                'severity': 'high',
                                'object_id': object_id,
                                'object_label': recent_tracks[0]['label'],
                                'time_stationary': time_stationary,
                                'frame': frame_number,
                                'timestamp': current_time,
                                'description': f'Object abandoned: {recent_tracks[0]["label"]}'
                            }
                            anomalies.append(anomaly)
        
        return anomalies
    
    def detect_crowd_formation(self, detections: List[Dict], frame_number: int) -> List[Dict]:
        """Detect crowd formation or gatherings"""
        anomalies = []
        current_time = time.time()
        
        # Count people in frame
        people = [d for d in detections if d['label'] == 'person']
        
        if len(people) > 5:  # Threshold for crowd
            # Calculate crowd density
            frame_area = 640 * 480  # Assuming standard frame size
            crowd_density = len(people) / frame_area
            
            if crowd_density > 0.0001:  # Adjust threshold as needed
                anomaly = {
                    'type': 'crowd_formation',
                    'severity': 'medium',
                    'people_count': len(people),
                    'crowd_density': crowd_density,
                    'frame': frame_number,
                    'timestamp': current_time,
                    'description': f'Crowd detected: {len(people)} people'
                }
                anomalies.append(anomaly)
        
        return anomalies
    
    def detect_suspicious_objects(self, detections: List[Dict], frame_number: int) -> List[Dict]:
        """Detect potentially suspicious objects"""
        anomalies = []
        current_time = time.time()
        
        suspicious_labels = ['bottle', 'cell phone', 'laptop']
        
        for detection in detections:
            if detection['label'] in suspicious_labels:
                # Check if object is in unusual location or context
                center = detection['center']
                
                # Example: Check if object is in center of frame (potential threat)
                frame_center = [320, 240]  # Assuming 640x480 frame
                distance_from_center = math.sqrt((center[0] - frame_center[0])**2 + 
                                               (center[1] - frame_center[1])**2)
                
                if distance_from_center < 100:  # Close to center
                    anomaly = {
                        'type': 'suspicious_object',
                        'severity': 'medium',
                        'object_label': detection['label'],
                        'confidence': detection['confidence'],
                        'position': center,
                        'frame': frame_number,
                        'timestamp': current_time,
                        'description': f'Suspicious object detected: {detection["label"]}'
                    }
                    anomalies.append(anomaly)
        
        return anomalies
    
    def calculate_area_covered(self, centers: List[List[float]]) -> float:
        """Calculate the area covered by movement"""
        if len(centers) < 2:
            return 0.0
        
        # Calculate bounding box of all positions
        x_coords = [center[0] for center in centers]
        y_coords = [center[1] for center in centers]
        
        width = max(x_coords) - min(x_coords)
        height = max(y_coords) - min(y_coords)
        
        # Return actual area (width * height) instead of perimeter
        return width * height
    
    def get_anomaly_statistics(self) -> Dict:
        """Get anomaly detection statistics"""
        if not self.detection_times:
            return {}
        
        # Count anomalies by type
        anomaly_counts = defaultdict(int)
        for anomaly in self.anomaly_history:
            anomaly_counts[anomaly['type']] += 1
        
        # Count by severity
        severity_counts = defaultdict(int)
        for anomaly in self.anomaly_history:
            severity_counts[anomaly['severity']] += 1
        
        return {
            'total_anomalies': len(self.anomaly_history),
            'anomaly_types': dict(anomaly_counts),
            'severity_distribution': dict(severity_counts),
            'average_detection_time': np.mean(self.detection_times) if self.detection_times else 0,
            'active_tracks': len(self.person_tracks),
            'abandoned_objects': len(self.abandoned_objects)
        }
    
    def cleanup(self):
        """Clean up resources"""
        self.person_tracks.clear()
        self.object_tracks.clear()
        self.abandoned_objects.clear()
        self.anomaly_history.clear()
        print("🧹 Anomaly detector cleaned up")

    def test_loitering_detection(self):
        """Test the loitering detection with simulated data"""
        print("🧪 Testing Loitering Detection...")
        
        # Simulate a person staying in one place
        test_time = time.time()
        
        # Create simulated tracking data for a loitering person
        loitering_tracks = []
        for i in range(10):  # 10 frames over 6 seconds
            track_data = {
                'frame': i + 1,
                'timestamp': test_time + i * 0.6,  # 0.6 seconds per frame
                'bbox': [100, 100, 200, 300],
                'center': [150 + i * 0.5, 200 + i * 0.3],  # Very minimal movement
                'confidence': 0.9
            }
            loitering_tracks.append(track_data)
        
        # Add to person tracks
        self.person_tracks['test_person_1'] = loitering_tracks
        
        # Debug: Print timing info
        print(f"   📊 Track count: {len(loitering_tracks)}")
        print(f"   ⏱️  Time span: {loitering_tracks[-1]['timestamp'] - loitering_tracks[0]['timestamp']:.1f}s")
        print(f"   🎯 Loitering threshold: {self.loitering_threshold}s")
        
        # Test detection
        anomalies = self.detect_loitering(10)
        
        print(f"✅ Loitering anomalies detected: {len(anomalies)}")
        for anomaly in anomalies:
            print(f"   🚨 {anomaly['type']}: {anomaly['description']}")
            print(f"      Severity: {anomaly['severity']}")
            print(f"      Duration: {anomaly['details']['time_spent']:.1f}s")
            print(f"      Area covered: {anomaly['details']['area_covered']:.1f} pixels")
            print(f"      Movement density: {anomaly['details']['movement_density']:.1f} px/s")
        
        return anomalies

# Example usage and testing
if __name__ == "__main__":
    # Test the anomaly detector
    detector = AnomalyDetector()
    
    print("🎯 Testing Enhanced Anomaly Detection System")
    print("=" * 50)
    
    # Test loitering detection specifically
    loitering_anomalies = detector.test_loitering_detection()
    
    print("\n📊 Overall System Test:")
    # Create test detections
    test_detections = [
        {
            'label': 'person',
            'bbox': [100, 100, 200, 300],
            'center': [150, 200],
            'confidence': 0.9
        }
    ]
    
    # Test full anomaly detection
    anomalies = detector.detect_anomalies(
        np.zeros((480, 640, 3)), 
        test_detections, 
        1
    )
    
    print(f"✅ Total anomalies detected: {len(anomalies)}")
    
    # Test statistics
    stats = detector.get_anomaly_statistics()
    print(f"📈 Anomaly stats: {stats}")
    
    # Cleanup
    detector.cleanup()
