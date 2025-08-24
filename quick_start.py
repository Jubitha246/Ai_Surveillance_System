#!/usr/bin/env python3
"""
Quick Start Demo for AI Surveillance System
Demonstrates the system with sample data and camera feed
"""

import cv2
import numpy as np
import time
import os
import sys
from datetime import datetime

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import SurveillanceSystem
from object_detector import ObjectDetector
from anomaly_detector import AnomalyDetector

def create_sample_video():
    """Create a sample video for demonstration"""
    print("🎬 Creating sample video...")
    
    # Create output directory
    os.makedirs("data", exist_ok=True)
    output_path = "/Home/Documents/avenue_dataset/training_videos/01.avi"
    
    # Video parameters
    width, height = 640, 480
    fps = 30
    duration = 10  # seconds
    total_frames = fps * duration
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Create sample frames with moving objects
    for frame_num in range(total_frames):
        # Create base frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Add background
        frame[:] = (50, 50, 50)  # Dark gray
        
        # Add moving "person" (rectangle)
        person_x = int(100 + 50 * np.sin(frame_num * 0.1))
        person_y = int(200 + 30 * np.cos(frame_num * 0.15))
        
        # Draw person
        cv2.rectangle(frame, (person_x, person_y), (person_x + 40, person_y + 80), (0, 255, 0), -1)
        cv2.circle(frame, (person_x + 20, person_y - 10), 15, (0, 255, 0), -1)
        
        # Add some "loitering" behavior (person stops moving)
        if 150 <= frame_num <= 200:
            cv2.rectangle(frame, (person_x, person_y), (person_x + 40, person_y + 80), (0, 0, 255), -1)
            cv2.circle(frame, (person_x + 20, person_y - 10), 15, (0, 0, 255), -1)
        
        # Add "abandoned object" (static rectangle)
        if frame_num > 100:
            cv2.rectangle(frame, (400, 300), (450, 350), (255, 0, 0), -1)
        
        # Add timestamp
        timestamp = f"Frame: {frame_num:03d} | Time: {frame_num/fps:.1f}s"
        cv2.putText(frame, timestamp, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add demo label
        cv2.putText(frame, "AI Surveillance Demo", (10, height - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        out.write(frame)
    
    out.release()
    print(f"✅ Sample video created: {output_path}")
    return output_path

def run_demo_with_sample_video():
    """Run demo with sample video"""
    print("🎯 Running demo with sample video...")
    
    # Create sample video if it doesn't exist
    video_path = "data/sample_surveillance.mp4"
    if not os.path.exists(video_path):
        video_path = create_sample_video()
    
    # Initialize surveillance system
    system = SurveillanceSystem()
    
    # Start monitoring
    system.start_monitoring(video_path=video_path)
    
    return system

def run_demo_with_camera():
    """Run demo with camera feed"""
    print("📹 Running demo with camera feed...")
    
    # Initialize surveillance system
    system = SurveillanceSystem()
    
    # Start monitoring with camera
    system.start_monitoring(camera_id=0)
    
    return system

def run_quick_tests():
    """Run quick tests of individual components"""
    print("🧪 Running quick component tests...")
    
    # Test object detector
    print("\n🔍 Testing Object Detector...")
    detector = ObjectDetector()
    
    # Create test frame
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(test_frame, (100, 100), (200, 300), (0, 255, 0), -1)
    
    detections = detector.detect(test_frame)
    print(f"✅ Object detector test: {len(detections)} detections")
    
    # Test anomaly detector
    print("\n🚨 Testing Anomaly Detector...")
    anomaly_detector = AnomalyDetector()
    
    anomalies = anomaly_detector.detect_anomalies(test_frame, detections, 1)
    print(f"✅ Anomaly detector test: {len(anomalies)} anomalies")
    
    # Cleanup
    detector.cleanup()
    anomaly_detector.cleanup()
    
    print("✅ All component tests passed!")

def main():
    """Main demo function"""
    print("🎯 AI Surveillance System - Quick Start Demo")
    print("=" * 60)
    
    print("\n📋 Available demo options:")
    print("1. Run with sample video (recommended for first time)")
    print("2. Run with camera feed")
    print("3. Process Avenue dataset (training videos)")
    print("4. Process Avenue dataset (testing videos)")
    print("5. Run component tests only")
    print("6. Exit")
    
    while True:
        try:
            choice = input("\n🎯 Select option (1-6): ").strip()
            
            if choice == "1":
                print("\n🎬 Starting demo with sample video...")
                system = run_demo_with_sample_video()
                break
                
            elif choice == "2":
                print("\n📹 Starting demo with camera...")
                system = run_demo_with_camera()
                break
                
            elif choice == "3":
                print("\n🎓 Processing Avenue training videos...")
                os.system("python process_avenue_dataset.py --training")
                return
                
            elif choice == "4":
                print("\n🧪 Processing Avenue testing videos...")
                os.system("python process_avenue_dataset.py --testing")
                return
                
            elif choice == "5":
                print("\n🧪 Running component tests...")
                run_quick_tests()
                return
                
            elif choice == "6":
                print("👋 Goodbye!")
                return
                
            else:
                print("❌ Invalid choice. Please select 1-6.")
                
        except KeyboardInterrupt:
            print("\n\n👋 Demo interrupted. Goodbye!")
            return
        except Exception as e:
            print(f"❌ Error: {e}")
            print("Please try again or select option 5 for component tests.")
    
    print("\n🎉 Demo completed!")
    print("\n📚 Next steps:")
    print("1. Explore the dashboard: streamlit run dashboard.py")
    print("2. Generate synthetic data: python synthetic_generator.py")
    print("3. Process Avenue dataset: python process_avenue_dataset.py --all")
    print("4. Check outputs in the 'outputs' directory")
    print("5. Review README.md for more information")

if __name__ == "__main__":
    main()
