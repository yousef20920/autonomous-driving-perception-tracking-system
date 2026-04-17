# Autonomous Driving Perception & Tracking System

**Tech Stack:** Python, PyTorch, OpenCV, YOLOv8

## Overview
Build a real-time computer vision pipeline for dashcam footage that detects road users and tracks them across frames.

The system should:
- Detect vehicles and pedestrians
- Maintain stable IDs over time
- Process video with low latency
- Measure FPS and end-to-end runtime performance

## Core Pipeline

```text
Video Input
→ Frame Reader
→ YOLOv8 Detector
→ Multi-Object Tracker
→ Visualization / Output
→ Metrics
```

## Main Components

### 1. Object Detection
Use YOLOv8 to detect:
- person
- bicycle
- car
- motorcycle
- bus
- truck

Use a lightweight model (such as YOLOv8n) for faster real-time inference.

### 2. Multi-Object Tracking
Assign persistent IDs to detected objects across frames.

Common tracker choices:
- SORT
- DeepSORT
- ByteTrack

### 3. Real-Time Processing
Use an asynchronous pipeline so frame reading, inference, and output run independently.

Benefits:
- Lower latency
- Better throughput
- Reduced idle time

### 4. Optimization
Improve CPU performance using:
- Smaller model sizes
- Lower input resolution
- Frame buffering
- Limited batching
- Frame skipping when overloaded

## Metrics to Measure

Track the following:

- Detection latency (ms)
- Tracking latency (ms)
- End-to-end latency (ms)
- FPS
- Number of tracked objects

## Build Plan

### Phase 1
Detection on video input.

### Phase 2
Add tracking with stable IDs.

### Phase 3
Add performance metrics.

### Phase 4
Convert to asynchronous pipeline.

### Phase 5
Optimize for real-time CPU execution.

## Resume Version

**Autonomous Driving Perception & Tracking System**  
- Built a real-time perception system using YOLOv8 to detect vehicles and pedestrians from dashcam streams.  
- Added multi-object tracking to preserve identities across frames.  
- Designed an asynchronous pipeline for low-latency execution.  
- Optimized CPU throughput and benchmarked FPS / latency.  

## Nice Future Improvements

- ONNX / OpenVINO deployment
- Lane detection
- Collision warning logic
- Night / weather testing
- Tracker comparisons

## Summary

This project demonstrates:
- Computer vision
- Real-time systems engineering
- Performance optimization
- Applied machine learning
