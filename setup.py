#!/usr/bin/env python3
"""
Setup script for AI Surveillance System
Installs dependencies and downloads required models
"""

import subprocess
import sys
import os
import platform

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible"""
    print("🐍 Checking Python version...")
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python 3.8+ required. Current version: {version.major}.{version.minor}")
        return False
    
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
    return True

def install_dependencies():
    """Install required Python packages"""
    print("📦 Installing Python dependencies...")
    
    # Upgrade pip first
    if not run_command("pip install --upgrade pip", "Upgrading pip"):
        return False
    
    # Install requirements
    if not run_command("pip install -r requirements.txt", "Installing requirements"):
        return False
    
    return True

def download_yolo_model():
    """Download YOLOv5 model"""
    print("🔍 Downloading YOLOv5 model...")
    
    try:
        # Try to import and download YOLOv5
        import torch
        from ultralytics import YOLO
        
        print("Downloading YOLOv5s model...")
        model = YOLO('yolov5s.pt')
        print("✅ YOLOv5 model downloaded successfully")
        return True
        
    except ImportError:
        print("❌ ultralytics not available. Installing...")
        if run_command("pip install ultralytics", "Installing ultralytics"):
            try:
                from ultralytics import YOLO
                model = YOLO('yolov5s.pt')
                print("✅ YOLOv5 model downloaded successfully")
                return True
            except Exception as e:
                print(f"❌ Failed to download YOLO model: {e}")
                return False
        return False
    except Exception as e:
        print(f"❌ Error downloading YOLO model: {e}")
        return False

def create_directories():
    """Create necessary directories"""
    print("📁 Creating directories...")
    
    directories = [
        "outputs",
        "models",
        "data",
        "synthetic_data",
        "logs"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created directory: {directory}")
    
    return True

def check_system_requirements():
    """Check system requirements"""
    print("💻 Checking system requirements...")
    
    # Check OS
    os_name = platform.system()
    print(f"Operating System: {os_name}")
    
    # Check available memory
    try:
        import psutil
        memory = psutil.virtual_memory()
        memory_gb = memory.total / (1024**3)
        print(f"Total Memory: {memory_gb:.1f} GB")
        
        if memory_gb < 4:
            print("⚠️  Warning: Less than 4GB RAM detected. Performance may be limited.")
        else:
            print("✅ Sufficient memory available")
    except ImportError:
        print("⚠️  psutil not available. Cannot check memory.")
    
    # Check GPU availability
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✅ GPU detected: {gpu_name} (Count: {gpu_count})")
        else:
            print("ℹ️  No GPU detected. Using CPU (slower performance)")
    except ImportError:
        print("⚠️  PyTorch not available. Cannot check GPU.")
    
    return True

def run_tests():
    """Run basic tests to verify installation"""
    print("🧪 Running basic tests...")
    
    tests = [
        ("import cv2", "OpenCV"),
        ("import torch", "PyTorch"),
        ("import numpy as np", "NumPy"),
        ("import streamlit as st", "Streamlit"),
        ("from ultralytics import YOLO", "Ultralytics")
    ]
    
    all_passed = True
    for import_statement, package_name in tests:
        try:
            exec(import_statement)
            print(f"✅ {package_name} import successful")
        except ImportError as e:
            print(f"❌ {package_name} import failed: {e}")
            all_passed = False
    
    return all_passed

def main():
    """Main setup function"""
    print("🚀 AI Surveillance System Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        print("❌ Setup cannot continue due to Python version incompatibility")
        return False
    
    # Check system requirements
    check_system_requirements()
    
    # Create directories
    if not create_directories():
        print("❌ Failed to create directories")
        return False
    
    # Install dependencies
    if not install_dependencies():
        print("❌ Failed to install dependencies")
        return False
    
    # Download YOLO model
    if not download_yolo_model():
        print("❌ Failed to download YOLO model")
        return False
    
    # Run tests
    if not run_tests():
        print("❌ Some tests failed")
        return False
    
    print("\n🎉 Setup completed successfully!")
    print("\n📋 Next steps:")
    print("1. Run the surveillance system: python main.py")
    print("2. Open the dashboard: streamlit run dashboard.py")
    print("3. Generate synthetic data: python synthetic_generator.py")
    print("\n📚 For more information, see README.md")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
