#!/usr/bin/env python3
"""
Test Script for AI Surveillance System
Verifies all components are working correctly
"""

import sys
import os
import time
import traceback
import numpy as np

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test if all required modules can be imported"""
    print("🧪 Testing module imports...")
    
    modules = [
        ("cv2", "OpenCV"),
        ("numpy", "NumPy"),
        ("torch", "PyTorch"),
        ("streamlit", "Streamlit"),
        ("ultralytics", "Ultralytics"),
        ("pandas", "Pandas"),
        ("plotly", "Plotly")
    ]
    
    all_passed = True
    for module_name, display_name in modules:
        try:
            __import__(module_name)
            print(f"✅ {display_name} imported successfully")
        except ImportError as e:
            print(f"❌ {display_name} import failed: {e}")
            all_passed = False
    
    return all_passed

def test_object_detector():
    """Test object detector functionality"""
    print("\n🔍 Testing Object Detector...")
    
    try:
        from object_detector import ObjectDetector
        
        detector = ObjectDetector()
        
        # Test with dummy frame
        import cv2
        
        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Test detection
        detections = detector.detect(test_frame)
        print(f"✅ Object detector test: {len(detections)} detections")
        
        # Test statistics
        stats = detector.get_detection_statistics()
        print(f"✅ Statistics retrieved: {len(stats)} metrics")
        
        detector.cleanup()
        return True
        
    except Exception as e:
        print(f"❌ Object detector test failed: {e}")
        traceback.print_exc()
        return False

def test_anomaly_detector():
    """Test anomaly detector functionality"""
    print("\n🚨 Testing Anomaly Detector...")
    
    try:
        from anomaly_detector import AnomalyDetector
        
        detector = AnomalyDetector()
        
        # Test with dummy data
        test_detections = [
            {
                'label': 'person',
                'bbox': [100, 100, 200, 300],
                'center': [150, 200],
                'confidence': 0.9
            }
        ]
        
        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Test anomaly detection
        anomalies = detector.detect_anomalies(test_frame, test_detections, 1)
        print(f"✅ Anomaly detection test: {len(anomalies)} anomalies")
        
        # Test statistics
        stats = detector.get_anomaly_statistics()
        print(f"✅ Statistics retrieved: {len(stats)} metrics")
        
        detector.cleanup()
        return True
        
    except Exception as e:
        print(f"❌ Anomaly detector test failed: {e}")
        traceback.print_exc()
        return False

def test_alert_manager():
    """Test alert manager functionality"""
    print("\n🚨 Testing Alert Manager...")
    
    try:
        from utils.alert_manager import AlertManager
        
        manager = AlertManager()
        
        # Test alert creation
        test_anomaly = {
            'type': 'loitering',
            'severity': 'medium',
            'description': 'Test anomaly for testing',
            'person_id': 'test_person'
        }
        
        alert_id = manager.add_alert(test_anomaly, 1)
        print(f"✅ Alert created: {alert_id}")
        
        # Test alert retrieval
        alerts = manager.get_alerts()
        print(f"✅ Alerts retrieved: {len(alerts)} alerts")
        
        # Test statistics
        stats = manager.get_alert_statistics()
        print(f"✅ Statistics retrieved: {len(stats)} metrics")
        
        # Test export
        export_path = manager.export_alerts("test_alerts.json")
        print(f"✅ Alerts exported to: {export_path}")
        
        # Cleanup
        manager.clear_alerts()
        manager.cleanup()
        
        # Remove test file
        if os.path.exists("test_alerts.json"):
            os.remove("test_alerts.json")
        
        return True
        
    except Exception as e:
        print(f"❌ Alert manager test failed: {e}")
        traceback.print_exc()
        return False

def test_video_processor():
    """Test video processor functionality"""
    print("\n🎬 Testing Video Processor...")
    
    try:
        from utils.video_processor import VideoProcessor
        
        processor = VideoProcessor()
        
        # Test frame operations
        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Test resize
        resized = processor.resize_frame(test_frame, (320, 240))
        print(f"✅ Frame resize test: {resized.shape}")
        
        # Test normalization
        normalized = processor.normalize_frame(test_frame)
        print(f"✅ Frame normalization test: {normalized.dtype}")
        
        # Test enhancement
        enhanced = processor.enhance_frame(test_frame, brightness=1.2, contrast=1.1)
        print(f"✅ Frame enhancement test: {enhanced.shape}")
        
        processor.cleanup()
        return True
        
    except Exception as e:
        print(f"❌ Video processor test failed: {e}")
        traceback.print_exc()
        return False

def test_surveillance_system():
    """Test main surveillance system"""
    print("\n🎯 Testing Surveillance System...")
    
    try:
        from main import SurveillanceSystem
        
        # Initialize system
        system = SurveillanceSystem()
        print("✅ Surveillance system initialized")
        
        # Test configuration loading
        config = system.config
        print(f"✅ Configuration loaded: {len(config)} settings")
        
        # Test statistics (empty system)
        stats = system.get_statistics()
        print(f"✅ Statistics retrieved: {len(stats)} metrics")
        
        return True
        
    except Exception as e:
        print(f"❌ Surveillance system test failed: {e}")
        traceback.print_exc()
        return False

def test_synthetic_generator():
    """Test synthetic data generator"""
    print("\n🎨 Testing Synthetic Data Generator...")
    
    try:
        from synthetic_generator import SyntheticDataGenerator
        
        # Initialize generator
        generator = SyntheticDataGenerator()
        print("✅ Synthetic data generator initialized")
        
        # Test model initialization
        if hasattr(generator, 'generator') and hasattr(generator, 'discriminator'):
            print("✅ GAN models initialized")
        else:
            print("⚠️  GAN models not fully initialized")
        
        generator.cleanup()
        return True
        
    except Exception as e:
        print(f"❌ Synthetic data generator test failed: {e}")
        traceback.print_exc()
        return False

def run_all_tests():
    """Run all system tests"""
    print("🚀 AI Surveillance System - System Test Suite")
    print("=" * 60)
    
    tests = [
        ("Module Imports", test_imports),
        ("Object Detector", test_object_detector),
        ("Anomaly Detector", test_anomaly_detector),
        ("Alert Manager", test_alert_manager),
        ("Video Processor", test_video_processor),
        ("Surveillance System", test_surveillance_system),
        ("Synthetic Generator", test_synthetic_generator)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Print summary
    print(f"\n{'='*60}")
    print("📊 TEST SUMMARY")
    print("=" * 60)
    
    passed = 0
    total = len(results)
    
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status}: {test_name}")
        if success:
            passed += 1
    
    print(f"\n🎯 Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready to use.")
        return True
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        return False

def main():
    """Main test function"""
    try:
        success = run_all_tests()
        
        if success:
            print("\n📋 Next steps:")
            print("1. Run quick demo: python quick_start.py")
            print("2. Start dashboard: streamlit run dashboard.py")
            print("3. Generate synthetic data: python synthetic_generator.py")
        else:
            print("\n🔧 Troubleshooting:")
            print("1. Check Python version (3.8+ required)")
            print("2. Install dependencies: pip install -r requirements.txt")
            print("3. Run setup: python setup.py")
        
        return success
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Testing interrupted by user")
        return False
    except Exception as e:
        print(f"\n❌ Unexpected error during testing: {e}")
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
