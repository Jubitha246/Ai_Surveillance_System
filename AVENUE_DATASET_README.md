# 🎯 Avenue Dataset Integration Guide

## 📚 Overview
This guide explains how to use the **UCSD Anomaly Detection Dataset (Avenue)** with our AI-Powered Surveillance System.

## 🗂️ Dataset Structure
The Avenue dataset is located at: `/home/jubi/Documents/avenue_dataset/`

```
avenue_dataset/
├── training_videos/     # 16 training videos (.avi format)
│   ├── 01.avi
│   ├── 02.avi
│   ├── ...
│   └── 16.avi
├── testing_videos/      # 21 testing videos (.avi format)
│   ├── 01.avi
│   ├── 02.avi
│   ├── ...
│   └── 21.avi
├── training_vol/        # Training volume data
└── testing_vol/         # Testing volume data
```

## 🚀 How to Use

### **Option 1: Quick Start Demo**
```bash
python quick_start.py
```
Then select:
- **Option 3**: Process Avenue training videos
- **Option 4**: Process Avenue testing videos

### **Option 2: Direct Dataset Processing**
```bash
# Process all videos (training + testing)
python process_avenue_dataset.py --all

# Process only training videos
python process_avenue_dataset.py --training

# Process only testing videos
python process_avenue_dataset.py --testing
```

### **Option 3: Main System with Dataset**
```bash
# Process entire dataset
python main.py --dataset

# Process training videos only
python main.py --training

# Process testing videos only
python main.py --testing
```

## 📊 What Happens During Processing

1. **Video Loading**: Each .avi file is loaded and analyzed
2. **Object Detection**: YOLOv5 identifies people, vehicles, and objects
3. **Anomaly Detection**: AI algorithms detect:
   - Loitering behavior
   - Unusual movements
   - Object abandonment
   - Crowd formation
   - Suspicious activities
4. **Results Export**: All findings saved to `outputs/avenue_dataset/`

## 📁 Output Structure
```
outputs/avenue_dataset/
├── training_results.json      # Training video results
├── testing_results.json       # Testing video results
├── complete_dataset_results.json  # Combined results
└── individual_video_results/  # Per-video detailed results
```

## 🎬 Video Information
- **Format**: AVI files
- **Resolution**: Various (typically 640x360 or similar)
- **FPS**: 25-30 frames per second
- **Duration**: 2-5 minutes per video
- **Content**: Campus surveillance footage

## 🔍 Expected Anomalies
The Avenue dataset contains:
- **Normal behavior**: Students walking, vehicles passing
- **Anomalies**: 
  - People running
  - Unusual object movements
  - Crowd gatherings
  - Suspicious loitering

## ⚡ Performance Tips

1. **Processing Speed**: System processes every 5th frame by default
2. **Memory Usage**: Large videos are processed in chunks
3. **GPU Acceleration**: YOLOv5 automatically uses GPU if available
4. **Progress Tracking**: Real-time progress updates during processing

## 🚨 Troubleshooting

### **Dataset Not Found**
```bash
# Check if dataset exists
ls -la /home/jubi/Documents/avenue_dataset/

# Verify video files
ls -la /home/jubi/Documents/avenue_dataset/training_videos/
```

### **Permission Issues**
```bash
# Fix permissions if needed
chmod -R 755 /home/jubi/Documents/avenue_dataset/
```

### **Memory Issues**
- Reduce processing frequency in `config.json`
- Process videos one by one instead of batch

## 📈 Expected Results

### **Training Videos (16 videos)**
- **Processing Time**: 10-20 minutes
- **Detections**: 500-1000+ objects
- **Anomalies**: 50-200+ suspicious activities

### **Testing Videos (21 videos)**
- **Processing Time**: 15-25 minutes
- **Detections**: 700-1500+ objects
- **Anomalies**: 100-300+ suspicious activities

## 🎯 For Hackathon Submission

1. **Run the complete dataset**: `python process_avenue_dataset.py --all`
2. **Take screenshots** of processing progress
3. **Show results** in the dashboard: `streamlit run dashboard.py`
4. **Include outputs** in your submission
5. **Highlight anomaly detection** capabilities

## 🔗 Additional Resources

- **Original Dataset Paper**: [UCSD Anomaly Detection](http://www.svcl.ucsd.edu/projects/anomaly/)
- **Dataset Download**: [Avenue Dataset](http://www.svcl.ucsd.edu/projects/anomaly/dataset.html)
- **Research Papers**: [Anomaly Detection Literature](https://arxiv.org/search/?query=anomaly+detection+video)

## 💡 Customization

You can modify:
- **Detection frequency** in `config.json`
- **Anomaly thresholds** in `anomaly_detector.py`
- **Output formats** in `process_avenue_dataset.py`
- **Processing parameters** for your specific needs

---

**🎉 Ready to process the Avenue dataset! Start with `python quick_start.py` and select option 3 or 4.**
