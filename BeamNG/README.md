# BeamNG Drive Video Processing System

A complete system for processing BeamNG Drive videos to create accurate top-down vehicle tracking maps.

## 📋 Specifications

- **Road width**: 10 meters
- **Road length**: 25 meters (from bottom of video frame)
- **Camera height**: 8 meters
- **Camera angle**: 43.5 degrees
- **Lane width**: 5 meters

## 📁 Folder Structure

```
BeamNG/
├── scripts/           # All Python scripts
├── videos/           # Place your video files here
├── models/           # YOLO model files (optional)
└── README.md         # This file
```

## 🎥 Video Setup

1. **Place your BeamNG video** in the `videos/` folder
2. **Rename it to** `beamng_video.mp4` (or specify filename when running)
3. **Supported formats**: MP4, AVI, MOV, MKV

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Navigate to the BeamNG folder
cd BeamNG

# Install required packages (if not already installed)
pip install opencv-python ultralytics numpy
```

### 2. Calibrate the System

```bash
cd scripts
python beamng_calibration.py
```

**Calibration Steps:**
1. Press **SPACE** to capture a frame
2. Use **'n'** (next) and **'p'** (previous) to navigate frames
3. Press **'t'** to apply theoretical calibration points
4. Click on **4 road corners** in order:
   - **Top-left** (red) - where road starts on left
   - **Top-right** (green) - where road starts on right  
   - **Bottom-left** (blue) - where road ends on left
   - **Bottom-right** (yellow) - where road ends on right
5. Press **'s'** to save calibration

### 3. Process Video

```bash
python beamng_main.py
```

**Controls:**
- **SPACE**: Pause/Resume
- **'g'**: Toggle coordinate grid
- **'d'**: Toggle detection visualization
- **'e'**: Toggle detection enhancement
- **'s'**: Save current frame
- **'r'**: Record output video
- **LEFT/RIGHT**: Navigate frames (when paused)
- **'q'**: Quit

## 📊 Features

### 🎯 Vehicle Detection
- **YOLO-based detection** optimized for BeamNG vehicles
- **Multi-scale processing** for better accuracy
- **Enhancement options** for difficult lighting
- **Real-time confidence scoring**

### 🗺️ Top-Down Mapping
- **Accurate road representation** (10m × 25m)
- **Lane markings** with center line
- **Distance markers** every 5 meters
- **Vehicle positioning** with orientation
- **Multiple vehicle support** with color coding

### 🔧 Homography Transformation
- **Pixel-to-world coordinate conversion**
- **Camera geometry compensation**
- **Perspective correction**
- **Calibration verification**

## 📄 File Descriptions

### Core Scripts

- **`beamng_main.py`** - Main video processing system
- **`beamng_calibration.py`** - Interactive calibration tool
- **`video_capture.py`** - Video loading and frame management
- **`beamng_detection.py`** - Vehicle detection system
- **`beamng_homography.py`** - Coordinate transformation
- **`beamng_map.py`** - Top-down map visualization

### Usage Examples

```bash
# Process specific video file
python beamng_main.py my_video.mp4

# Calibrate specific video
python beamng_calibration.py my_video.mp4

# Test individual components
python beamng_detection.py    # Test detection
python beamng_map.py         # Test map creation
python video_capture.py      # Test video loading
```

## 🎛️ Customization

### Adjust Road Specifications

Edit values in any script:

```python
# Road dimensions
road_width_m = 10.0      # Change road width
road_length_m = 25.0     # Change road length
lane_width_m = 5.0       # Change lane width

# Camera specifications  
camera_height_m = 8.0    # Change camera height
camera_angle_deg = 43.5  # Change camera angle
```

### Detection Parameters

In `beamng_detection.py`:

```python
# Confidence thresholds
conf_threshold = 0.3     # Lower = more detections
iou_threshold = 0.5      # NMS overlap threshold

# Enhancement options
enhance_detection = True  # Multi-scale processing
```

### Map Visualization

In `beamng_map.py`:

```python
# Map scale (pixels per meter)
map_scale = 15           # Higher = larger map

# Vehicle dimensions
car_length_m = 4.5       # Typical car length
car_width_m = 1.8        # Typical car width
```

## 🔍 Troubleshooting

### Video Not Loading
- Check video file path and format
- Ensure video is in `videos/` folder
- Try different video formats (MP4 recommended)

### Poor Detection
- Run calibration first
- Try detection enhancement ('e' key)
- Adjust confidence thresholds
- Use better quality video

### Inaccurate Positioning
- Recalibrate with precise road corner clicks
- Use theoretical calibration as starting point
- Verify camera specifications match your setup

### Performance Issues
- Disable detection enhancement
- Reduce video resolution
- Process shorter video segments

## 📈 Output

The system generates:

1. **Real-time visualization** - Video + top-down map
2. **Saved frames** - Individual frame captures
3. **Output videos** - Combined video + map recording
4. **Position data** - Vehicle coordinates in meters

## 🎯 Tips for Best Results

1. **Use high-quality video** with clear road markings
2. **Calibrate carefully** - precise corner clicking is crucial
3. **Choose good frames** for calibration (clear road view)
4. **Verify calibration** using the built-in verification
5. **Adjust detection settings** based on your video quality

## 🔧 Technical Details

- **Coordinate System**: Origin at top-left of road, Y-axis pointing down
- **Units**: All measurements in meters
- **Frame Rate**: Processes at original video frame rate
- **Output Format**: MP4 video, JPG images
- **Detection Classes**: Cars, trucks, motorcycles, buses

---

**Ready to process your BeamNG Drive videos!** 🚗💨
