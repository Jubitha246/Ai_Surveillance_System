#!/usr/bin/env python3
"""
AI-Powered Surveillance System
Main entry point for the surveillance system
"""

import cv2
import numpy as np
import time
import json
import os
from datetime import datetime
from pathlib import Path
import glob

from object_detector import ObjectDetector
from anomaly_detector import AnomalyDetector
from utils.video_processor import VideoProcessor
from utils.alert_manager import AlertManager

class SurveillanceSystem:
    def __init__(self, config_path="config.json"):
        """Initialize the surveillance system"""
        self.config = self.load_config(config_path)
        self.object_detector = ObjectDetector()
        self.anomaly_detector = AnomalyDetector()
        self.video_processor = VideoProcessor()
        self.alert_manager = AlertManager()
        
        # Initialize tracking variables
        self.frame_count = 0
        self.detection_history = []
        self.anomaly_threshold = self.config.get('anomaly_threshold', 0.7)
        
        print("🚀 AI Surveillance System Initialized!")
        print(f"Anomaly Threshold: {self.anomaly_threshold}")
    
    def load_config(self, config_path):
        """Load configuration file"""
        default_config = {
            "anomaly_threshold": 0.7,
            "detection_interval": 1,
            "save_output": True,
            "output_path": "outputs",
            "alert_cooldown": 30
        }
        
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    config = json.load(f)
                    default_config.update(config)
            except:
                print(f"⚠️  Error loading config from {config_path}, using defaults")
        
        return default_config
    
    def start_monitoring(self, video_path="/home/jubi/Documents/avenue_dataset/training_videos", camera_id=0, dataset_mode=False):
        """Start monitoring video feed, camera, or dataset"""
        if dataset_mode:
            print(f"📚 Starting dataset processing mode from: {video_path}")
            self.process_dataset(video_path)
        elif video_path and os.path.exists(video_path):
            if os.path.isdir(video_path):
                print(f"📁 Processing directory: {video_path}")
                self.process_video_directory(video_path)
            else:
                print(f"📹 Starting monitoring from video: {video_path}")
                self.monitor_video(video_path)
        else:
            print(f"📹 Starting monitoring from camera: {camera_id}")
            self.monitor_camera(camera_id)
    
    def process_dataset(self, dataset_path):
        """Process entire Avenue dataset"""
        if not os.path.exists(dataset_path):
            print(f"❌ Dataset path not found: {dataset_path}")
            return
        
        # Get all video files
        video_extensions = ['.avi', '.mp4', '.mov', '.mkv']
        video_files = []
        
        for ext in video_extensions:
            video_files.extend(glob.glob(os.path.join(dataset_path, f"*{ext}")))
        
        if not video_files:
            print(f"❌ No video files found in dataset: {dataset_path}")
            return
        
        print(f"📊 Found {len(video_files)} videos in dataset")
        
        # Process each video
        for i, video_file in enumerate(video_files, 1):
            print(f"\n🎬 Processing video {i}/{len(video_files)}: {os.path.basename(video_file)}")
            try:
                self.monitor_video(video_file)
                print(f"✅ Completed: {os.path.basename(video_file)}")
            except Exception as e:
                print(f"❌ Error processing {os.path.basename(video_file)}: {str(e)}")
                continue
        
        print(f"\n🎉 Dataset processing complete! Processed {len(video_files)} videos.")
    
    def process_video_directory(self, directory_path):
        """Process all videos in a directory"""
        video_extensions = ['.avi', '.mp4', '.mov', '.mkv']
        video_files = []
        
        for ext in video_extensions:
            video_files.extend(glob.glob(os.path.join(directory_path, f"*{ext}")))
        
        if not video_files:
            print(f"❌ No video files found in directory: {directory_path}")
            return
        
        print(f"📊 Found {len(video_files)} videos in directory")
        
        # Process each video
        for i, video_file in enumerate(video_files, 1):
            print(f"\n🎬 Processing video {i}/{len(video_files)}: {os.path.basename(video_file)}")
            try:
                self.monitor_video(video_file)
                print(f"✅ Completed: {os.path.basename(video_file)}")
            except Exception as e:
                print(f"❌ Error processing {os.path.basename(video_file)}: {str(e)}")
                continue
    
    def monitor_video(self, video_path):
        """Monitor pre-recorded video file"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"❌ Error: Could not open video {video_path}")
            return
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📊 Video Info: {fps} FPS, {total_frames} frames")
        
        self.process_video_stream(cap, video_path)
        cap.release()
    
    def monitor_camera(self, camera_id):
        """Monitor live camera feed"""
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print(f"❌ Error: Could not open camera {camera_id}")
            return
        
        print("📹 Live camera monitoring started. Press 'q' to quit.")
        self.process_video_stream(cap, f"camera_{camera_id}")
        cap.release()
    
    def process_video_stream(self, cap, source_name):
        """Process video stream frame by frame"""
        output_path = None
        if self.config.get('save_output', True):
            output_path = self.setup_output_video(cap, source_name)
        
        frame_count = 0
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process frame every N frames for performance
            if frame_count % self.config.get('detection_interval', 1) == 0:
                processed_frame, detections, anomalies = self.process_frame(frame, frame_count)
                
                # Save processed frame if output is enabled
                if output_path:
                    output_path.write(processed_frame)
                
                # Display frame (for debugging)
                cv2.imshow('AI Surveillance System', processed_frame)
                
                # Handle key presses
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            # Show progress for video files
            if hasattr(cap, 'get') and cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0:
                progress = (frame_count / int(cap.get(cv2.CAP_PROP_FRAME_COUNT))) * 100
                if frame_count % 30 == 0:  # Update every 30 frames
                    print(f"📊 Progress: {progress:.1f}% ({frame_count} frames)")
        
        # Cleanup
        if output_path:
            output_path.release()
        cv2.destroyAllWindows()
        
        # Print summary
        elapsed_time = time.time() - start_time
        print(f"\n✅ Processing complete!")
        print(f"📊 Frames processed: {frame_count}")
        print(f"⏱️  Time elapsed: {elapsed_time:.2f} seconds")
        print(f"🚨 Anomalies detected: {len(self.alert_manager.get_alerts())}")
    
    def process_frame(self, frame, frame_number):
        """Process a single frame for object detection and anomaly detection"""
        # Object detection
        detections = self.object_detector.detect(frame)
        
        # Anomaly detection
        anomalies = self.anomaly_detector.detect_anomalies(frame, detections, frame_number)
        
        # Update detection history
        self.detection_history.append({
            'frame': frame_number,
            'detections': detections,
            'anomalies': anomalies,
            'timestamp': datetime.now().isoformat()
        })
        
        # Generate alerts for anomalies
        if anomalies:
            for anomaly in anomalies:
                self.alert_manager.add_alert(anomaly, frame_number)
        
        # Draw results on frame
        processed_frame = self.draw_results(frame, detections, anomalies)
        
        return processed_frame, detections, anomalies
    
    def draw_results(self, frame, detections, anomalies):
        """Draw detection results and anomalies on frame"""
        # Draw object detections
        for detection in detections:
            bbox = detection['bbox']
            label = detection['label']
            confidence = detection['confidence']
            
            # Draw bounding box
            cv2.rectangle(frame, 
                         (int(bbox[0]), int(bbox[1])), 
                         (int(bbox[2]), int(bbox[3])), 
                         (0, 255, 0), 2)
            
            # Draw label
            cv2.putText(frame, f"{label}: {confidence:.2f}", 
                       (int(bbox[0]), int(bbox[1] - 10)), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Draw anomalies
        for anomaly in anomalies:
            anomaly_type = anomaly['type']
            severity = anomaly['severity']
            
            # Color based on severity
            color = (0, 0, 255) if severity == 'high' else (0, 165, 255)
            
            # Draw anomaly indicator
            cv2.putText(frame, f"🚨 {anomaly_type.upper()}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       1, color, 2)
            
            # Draw timestamp
            cv2.putText(frame, datetime.now().strftime("%H:%M:%S"), 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (255, 255, 255), 2)
        
        return frame
    
    def setup_output_video(self, cap, source_name):
        """Setup output video writer"""
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create output directory
        os.makedirs(self.config['output_path'], exist_ok=True)
        
        # Generate output filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"{self.config['output_path']}/surveillance_{source_name}_{timestamp}.mp4"
        
        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        output_path = cv2.VideoWriter(output_filename, fourcc, fps, (width, height))
        
        print(f"💾 Output will be saved to: {output_filename}")
        return output_path
    
    def get_statistics(self):
        """Get system statistics"""
        total_frames = len(self.detection_history)
        total_detections = sum(len(frame['detections']) for frame in self.detection_history)
        total_anomalies = sum(len(frame['anomalies']) for frame in self.detection_history)
        
        return {
            'total_frames': total_frames,
            'total_detections': total_detections,
            'total_anomalies': total_anomalies,
            'anomaly_rate': total_anomalies / max(total_frames, 1),
            'alerts': self.alert_manager.get_alerts()
        }
    
    def export_results(self, output_path="results.json"):
        """Export detection results to JSON"""
        results = {
            'timestamp': datetime.now().isoformat(),
            'statistics': self.get_statistics(),
            'detection_history': self.detection_history
        }
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"📄 Results exported to: {output_path}")

def main():
    """Main function to run the surveillance system"""
    print("🎯 AI-Powered Surveillance System")
    print("=" * 50)
    
    # Initialize system
    system = SurveillanceSystem()
    
    # Check for command line arguments
    import sys
    if len(sys.argv) > 1:
        if sys.argv[1] == "--dataset":
            # Process entire Avenue dataset
            print("📚 Dataset mode activated!")
            system.start_monitoring(dataset_mode=True)
        elif sys.argv[1] == "--training":
            # Process training videos only
            print("🎓 Training videos mode activated!")
            system.start_monitoring(video_path="/home/jubi/Documents/avenue_dataset/training_videos")
        elif sys.argv[1] == "--testing":
            # Process testing videos only
            print("🧪 Testing videos mode activated!")
            system.start_monitoring(video_path="/home/jubi/Documents/avenue_dataset/testing_videos")
        else:
            # Process specific video file
            video_path = sys.argv[1]
            if os.path.exists(video_path):
                system.start_monitoring(video_path=video_path)
            else:
                print(f"❌ Video file not found: {video_path}")
    else:
        # Show usage options
        print("\n📖 Usage Options:")
        print("  python main.py --dataset          # Process entire Avenue dataset")
        print("  python main.py --training         # Process training videos only")
        print("  python main.py --testing          # Process testing videos only")
        print("  python main.py <video_file>       # Process specific video file")
        print("  python main.py                    # Start with camera")
        print("\n🎬 Starting with camera...")
        system.start_monitoring(camera_id=0)
    
    # Export results
    system.export_results()

if __name__ == "__main__":
    main()
