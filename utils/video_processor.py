#!/usr/bin/env python3
"""
Video Processing Utilities
Handles video operations, preprocessing, and frame manipulation
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional
import os

class VideoProcessor:
    def __init__(self):
        """Initialize video processor"""
        self.supported_formats = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
    
    def load_video(self, video_path: str) -> Optional[cv2.VideoCapture]:
        """
        Load video file
        
        Args:
            video_path: Path to video file
            
        Returns:
            VideoCapture object or None if failed
        """
        if not os.path.exists(video_path):
            print(f"❌ Video file not found: {video_path}")
            return None
        
        # Check file format
        file_ext = os.path.splitext(video_path)[1].lower()
        if file_ext not in self.supported_formats:
            print(f"⚠️  Unsupported video format: {file_ext}")
            print(f"Supported formats: {', '.join(self.supported_formats)}")
        
        # Load video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Failed to open video: {video_path}")
            return None
        
        return cap
    
    def get_video_info(self, cap: cv2.VideoCapture) -> dict:
        """
        Get video information
        
        Args:
            cap: VideoCapture object
            
        Returns:
            Dictionary with video information
        """
        info = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'duration': 0
        }
        
        if info['fps'] > 0:
            info['duration'] = info['frame_count'] / info['fps']
        
        return info
    
    def resize_frame(self, frame: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """
        Resize frame to target size
        
        Args:
            frame: Input frame
            target_size: Target (width, height)
            
        Returns:
            Resized frame
        """
        return cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
    
    def normalize_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Normalize frame values to 0-1 range
        
        Args:
            frame: Input frame
            
        Returns:
            Normalized frame
        """
        return frame.astype(np.float32) / 255.0
    
    def enhance_frame(self, frame: np.ndarray, 
                     brightness: float = 1.0, 
                     contrast: float = 1.0) -> np.ndarray:
        """
        Enhance frame with brightness and contrast adjustments
        
        Args:
            frame: Input frame
            brightness: Brightness multiplier
            contrast: Contrast multiplier
            
        Returns:
            Enhanced frame
        """
        enhanced = cv2.convertScaleAbs(frame, alpha=contrast, beta=brightness)
        return enhanced
    
    def apply_gaussian_blur(self, frame: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """
        Apply Gaussian blur to frame
        
        Args:
            frame: Input frame
            kernel_size: Blur kernel size
            
        Returns:
            Blurred frame
        """
        return cv2.GaussianBlur(frame, (kernel_size, kernel_size), 0)
    
    def extract_frames(self, video_path: str, 
                      output_dir: str = "extracted_frames",
                      frame_interval: int = 1) -> List[str]:
        """
        Extract frames from video
        
        Args:
            video_path: Path to video file
            output_dir: Output directory for frames
            frame_interval: Extract every Nth frame
            
        Returns:
            List of extracted frame paths
        """
        cap = self.load_video(video_path)
        if cap is None:
            return []
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        frame_paths = []
        frame_count = 0
        extracted_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_interval == 0:
                # Save frame
                frame_filename = f"frame_{extracted_count:06d}.jpg"
                frame_path = os.path.join(output_dir, frame_filename)
                
                cv2.imwrite(frame_path, frame)
                frame_paths.append(frame_path)
                extracted_count += 1
            
            frame_count += 1
        
        cap.release()
        print(f"📸 Extracted {extracted_count} frames to {output_dir}")
        
        return frame_paths
    
    def create_video_from_frames(self, frame_paths: List[str], 
                                output_path: str,
                                fps: int = 30) -> bool:
        """
        Create video from frame images
        
        Args:
            frame_paths: List of frame image paths
            output_path: Output video path
            fps: Frames per second
            
        Returns:
            True if successful, False otherwise
        """
        if not frame_paths:
            print("❌ No frame paths provided")
            return False
        
        # Read first frame to get dimensions
        first_frame = cv2.imread(frame_paths[0])
        if first_frame is None:
            print("❌ Failed to read first frame")
            return False
        
        height, width = first_frame.shape[:2]
        
        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            print("❌ Failed to create video writer")
            return False
        
        # Write frames
        for frame_path in frame_paths:
            frame = cv2.imread(frame_path)
            if frame is not None:
                out.write(frame)
        
        out.release()
        print(f"🎬 Video created: {output_path}")
        
        return True
    
    def get_frame_at_time(self, cap: cv2.VideoCapture, 
                          target_time: float) -> Optional[np.ndarray]:
        """
        Get frame at specific time
        
        Args:
            cap: VideoCapture object
            target_time: Target time in seconds
            
        Returns:
            Frame at target time or None if failed
        """
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            return None
        
        target_frame = int(target_time * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        
        ret, frame = cap.read()
        if ret:
            return frame
        
        return None
    
    def create_thumbnail(self, frame: np.ndarray, 
                        size: Tuple[int, int] = (320, 240)) -> np.ndarray:
        """
        Create thumbnail from frame
        
        Args:
            frame: Input frame
            size: Thumbnail size (width, height)
            
        Returns:
            Thumbnail frame
        """
        return self.resize_frame(frame, size)
    
    def detect_motion(self, frame1: np.ndarray, 
                     frame2: np.ndarray, 
                     threshold: float = 30.0) -> Tuple[bool, float]:
        """
        Detect motion between two frames
        
        Args:
            frame1: First frame
            frame2: Second frame
            threshold: Motion detection threshold
            
        Returns:
            Tuple of (motion_detected, motion_score)
        """
        # Convert to grayscale
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        
        # Calculate difference
        diff = cv2.absdiff(gray1, gray2)
        
        # Apply threshold
        _, thresh = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
        
        # Calculate motion score
        motion_score = np.sum(thresh) / (thresh.shape[0] * thresh.shape[1])
        
        # Determine if motion detected
        motion_detected = motion_score > threshold
        
        return motion_detected, motion_score
    
    def cleanup(self):
        """Clean up resources"""
        pass

# Example usage
if __name__ == "__main__":
    processor = VideoProcessor()
    
    # Test with a sample video (if available)
    test_video = "sample_video.mp4"
    
    if os.path.exists(test_video):
        cap = processor.load_video(test_video)
        if cap:
            info = processor.get_video_info(cap)
            print(f"Video info: {info}")
            cap.release()
    else:
        print("No test video found. Create a sample_video.mp4 file to test.")
