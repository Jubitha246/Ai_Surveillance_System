#!/usr/bin/env python3
"""
Avenue Dataset Processor for AI Surveillance System
Processes the UCSD Anomaly Detection Dataset
"""

import os
import sys
import glob
import cv2
import json
import time
from datetime import datetime
from pathlib import Path

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from object_detector import ObjectDetector
from anomaly_detector import AnomalyDetector
from utils.alert_manager import AlertManager

class AvenueDatasetProcessor:
    def __init__(self):
        """Initialize the dataset processor"""
        self.object_detector = ObjectDetector()
        self.anomaly_detector = AnomalyDetector()
        self.alert_manager = AlertManager()
        
        # Dataset paths
        self.dataset_root = "/home/jubi/Documents/avenue_dataset"
        self.training_path = os.path.join(self.dataset_root, "training_videos")
        self.testing_path = os.path.join(self.dataset_root, "testing_videos")
        
        # Output paths
        self.output_dir = "outputs/avenue_dataset"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Statistics
        self.stats = {
            'total_videos': 0,
            'processed_videos': 0,
            'failed_videos': 0,
            'total_frames': 0,
            'total_detections': 0,
            'total_anomalies': 0,
            'processing_time': 0
        }
    
    def process_training_videos(self):
        """Process all training videos"""
        print("🎓 Processing Training Videos...")
        return self._process_video_directory(self.training_path, "training")
    
    def process_testing_videos(self):
        """Process all testing videos"""
        print("🧪 Processing Testing Videos...")
        return self._process_video_directory(self.testing_path, "testing")
    
    def process_all_videos(self):
        """Process both training and testing videos"""
        print("📚 Processing Complete Avenue Dataset...")
        
        start_time = time.time()
        
        # Process training videos
        training_results = self.process_training_videos()
        
        # Process testing videos
        testing_results = self.process_testing_videos()
        
        # Calculate total processing time
        self.stats['processing_time'] = time.time() - start_time
        
        # Combine results
        all_results = {
            'training': training_results,
            'testing': testing_results,
            'overall_stats': self.stats
        }
        
        # Save combined results
        self._save_results(all_results, "complete_dataset_results.json")
        
        return all_results
    
    def _process_video_directory(self, directory_path, dataset_type):
        """Process all videos in a directory"""
        if not os.path.exists(directory_path):
            print(f"❌ Directory not found: {directory_path}")
            return []
        
        # Find all video files
        video_files = self._find_video_files(directory_path)
        
        if not video_files:
            print(f"❌ No video files found in: {directory_path}")
            return []
        
        print(f"📊 Found {len(video_files)} videos in {dataset_type} set")
        
        results = []
        
        for i, video_file in enumerate(video_files, 1):
            print(f"\n🎬 Processing {dataset_type} video {i}/{len(video_files)}: {os.path.basename(video_file)}")
            
            try:
                video_result = self._process_single_video(video_file, dataset_type, i)
                results.append(video_result)
                self.stats['processed_videos'] += 1
                print(f"✅ Completed: {os.path.basename(video_file)}")
                
            except Exception as e:
                print(f"❌ Error processing {os.path.basename(video_file)}: {str(e)}")
                self.stats['failed_videos'] += 1
                continue
        
        # Save individual results
        self._save_results(results, f"{dataset_type}_results.json")
        
        return results
    
    def _process_single_video(self, video_path, dataset_type, video_index):
        """Process a single video file"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise Exception(f"Could not open video: {video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"   📊 Video Info: {fps} FPS, {total_frames} frames, {width}x{height}")
        
        # Process frames
        frame_results = []
        detection_count = 0
        anomaly_count = 0
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process every 5th frame for performance (adjust as needed)
            if frame_count % 5 == 0:
                # Object detection
                detections = self.object_detector.detect(frame)
                detection_count += len(detections)
                
                # Anomaly detection
                anomalies = self.anomaly_detector.detect_anomalies(frame, detections, frame_count)
                anomaly_count += len(anomalies)
                
                # Store frame results
                frame_results.append({
                    'frame_number': frame_count,
                    'detections': detections,
                    'anomalies': anomalies,
                    'timestamp': frame_count / fps
                })
                
                # Show progress
                if frame_count % 100 == 0:
                    progress = (frame_count / total_frames) * 100
                    print(f"   📈 Progress: {progress:.1f}% ({frame_count}/{total_frames})")
        
        cap.release()
        
        # Update statistics
        self.stats['total_frames'] += frame_count
        self.stats['total_detections'] += detection_count
        self.stats['total_anomalies'] += anomaly_count
        
        # Create video result
        video_result = {
            'video_path': video_path,
            'video_name': os.path.basename(video_path),
            'dataset_type': dataset_type,
            'video_index': video_index,
            'video_properties': {
                'fps': fps,
                'total_frames': total_frames,
                'width': width,
                'height': height
            },
            'processing_results': {
                'frames_processed': len(frame_results),
                'detections_found': detection_count,
                'anomalies_detected': anomaly_count,
                'frame_results': frame_results
            }
        }
        
        return video_result
    
    def _find_video_files(self, directory_path):
        """Find all video files in a directory"""
        video_extensions = ['.avi', '.mp4', '.mov', '.mkv']
        video_files = []
        
        for ext in video_extensions:
            video_files.extend(glob.glob(os.path.join(directory_path, f"*{ext}")))
        
        # Sort files for consistent processing order
        video_files.sort()
        
        return video_files
    
    def _save_results(self, results, filename):
        """Save results to JSON file"""
        output_path = os.path.join(self.output_dir, filename)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"💾 Results saved to: {output_path}")
    
    def print_summary(self):
        """Print processing summary"""
        print("\n" + "="*60)
        print("📊 AVENUE DATASET PROCESSING SUMMARY")
        print("="*60)
        print(f"🎬 Total Videos: {self.stats['total_videos']}")
        print(f"✅ Processed: {self.stats['processed_videos']}")
        print(f"❌ Failed: {self.stats['failed_videos']}")
        print(f"🖼️  Total Frames: {self.stats['total_frames']:,}")
        print(f"🔍 Total Detections: {self.stats['total_detections']:,}")
        print(f"🚨 Total Anomalies: {self.stats['total_anomalies']:,}")
        print(f"⏱️  Processing Time: {self.stats['processing_time']:.2f} seconds")
        print(f"📁 Output Directory: {self.output_dir}")
        print("="*60)

def main():
    """Main function"""
    print("🎯 Avenue Dataset Processor for AI Surveillance System")
    print("=" * 60)
    
    processor = AvenueDatasetProcessor()
    
    # Check command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == "--training":
            processor.process_training_videos()
        elif sys.argv[1] == "--testing":
            processor.process_testing_videos()
        elif sys.argv[1] == "--all":
            processor.process_all_videos()
        else:
            print("❌ Invalid argument. Use --training, --testing, or --all")
            return
    else:
        # Default: process all videos
        processor.process_all_videos()
    
    # Print summary
    processor.print_summary()

if __name__ == "__main__":
    main()