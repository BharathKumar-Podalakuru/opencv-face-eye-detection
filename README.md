# Advanced Face and Eye Detection System

A sophisticated real-time face and eye detection application with multiple detection methods, blink detection, facial landmarks, and advanced features like recording and screenshot capabilities.

## 🌟 Features

### Detection Capabilities
- **Multiple Detection Methods**
  - Haar Cascade (fast, lightweight)
  - DNN-based Caffe model (more accurate)
  - DNN-based TensorFlow model (production-ready)
- **Eye Detection** with multiple cascade options
- **Blink Detection** with real-time counting
- **Facial Landmarks** detection (5 key points)
- **Multi-face Detection** support

### Real-time Features
- **FPS Counter** for performance monitoring
- **Processing Time** display
- **Live Statistics** (face count, blink count)
- **Adjustable Parameters** via configuration

### Recording & Capture
- **Screenshot Capture** (PNG/JPG)
- **Video Recording** (MP4/AVI)
- **Timestamp-based** file naming
- **Organized Output** directories

### Visual Enhancements
- **Color-coded Bounding Boxes**
  - Blue boxes for faces
  - Green circles for eyes
  - Yellow dots for landmarks
- **Information Panel** with semi-transparent overlay
- **Interactive Controls Help** display
- **Confidence Scores** for DNN models
- **Face Blur** mode for privacy

### User Interface
- **Keyboard Controls** for all features
- **Toggle-able Help Menu**
- **Pause/Resume** functionality
- **Configurable Display** options

## 📋 Requirements

```
opencv-python>=4.5.0
numpy>=1.19.0
```

## 🚀 Installation

1. **Clone or download the project**
   ```bash
   cd Enhanced-Face-Eye-Detection
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   python main.py
   ```

## 🎮 Controls

| Key | Action |
|-----|--------|
| `Q` | Quit application |
| `S` | Take screenshot |
| `R` | Start/Stop recording |
| `H` | Toggle help menu |
| `B` | Toggle face blur |
| `L` | Toggle landmarks display |
| `SPACE` | Pause/Resume |
| `C` | Reset blink counter |

## ⚙️ Configuration

The application uses a `config.json` file for customization. On first run, a default configuration file is created automatically.

### Key Configuration Options

```json
{
  "detection": {
    "method": "haar",                    // haar, dnn_caffe, dnn_tensorflow
    "confidence_threshold": 0.5,
    "use_eye_tree_cascade": true,
    "detect_landmarks": true
  },
  "video": {
    "camera_index": 0,
    "width": 1280,
    "height": 720,
    "fps": 30
  },
  "display": {
    "show_fps": true,
    "show_blink_count": true,
    "show_landmarks": true,
    "face_box_color": [255, 0, 0],
    "eye_box_color": [0, 255, 0]
  }
}
```

### Detection Methods

1. **Haar Cascade** (Default)
   - Fast and lightweight
   - Works on CPU
   - Good for real-time applications
   - No additional models required

2. **DNN Caffe**
   - More accurate than Haar
   - Requires model files in `models/` directory
   - Better face detection in various angles

3. **DNN TensorFlow**
   - Production-ready accuracy
   - Requires model files in `models/` directory
   - Best for accuracy-critical applications

## 📁 Project Structure

```
Enhanced-Face-Eye-Detection/
├── main.py              # Main application entry point
├── detector.py          # Detection classes (Face, Eye, Landmark, FPS)
├── config.py            # Configuration management
├── utils.py             # Utility functions (drawing, recording, etc.)
├── requirements.txt     # Python dependencies
├── config.json          # Configuration file (auto-generated)
├── README.md            # Documentation
├── screenshots/         # Screenshot output directory
├── recordings/          # Video recording output directory
└── models/             # DNN model files (optional)
    ├── deploy.prototxt
    ├── res10_300x300_ssd_iter_140000.caffemodel
    ├── opencv_face_detector.pbtxt
    └── opencv_face_detector_uint8.pb
```

## 🔧 Advanced Usage

### Using DNN Models

To use DNN-based detection methods, download the required model files:

#### Caffe Model
```bash
# Create models directory
mkdir models

# Download Caffe model files
# deploy.prototxt
# res10_300x300_ssd_iter_140000.caffemodel
```

#### TensorFlow Model
```bash
# Download TensorFlow model files
# opencv_face_detector.pbtxt
# opencv_face_detector_uint8.pb
```

Then update `config.json`:
```json
{
  "detection": {
    "method": "dnn_caffe"  // or "dnn_tensorflow"
  }
}
```

### Customizing Colors

Edit `config.json` to change colors (BGR format):
```json
{
  "display": {
    "face_box_color": [255, 0, 0],      // Blue
    "eye_box_color": [0, 255, 0],       // Green
    "landmark_color": [0, 255, 255],    // Yellow
    "text_color": [255, 255, 255]       // White
  }
}
```

### Performance Optimization

For lower-end systems, enable frame resizing:
```json
{
  "performance": {
    "resize_frame": true,
    "resize_width": 640
  }
}
```

## 📊 Features Explained

### Blink Detection
- Tracks eye visibility across frames
- Counts total blinks in session
- Uses consecutive frame analysis
- Configurable sensitivity

### Facial Landmarks
- Detects 5 key facial points:
  - Left eye
  - Right eye
  - Nose
  - Left mouth corner
  - Right mouth corner

### FPS Counter
- Real-time frame rate calculation
- 30-frame moving average
- Performance monitoring

### Recording System
- Records processed video with all overlays
- Supports MP4 and AVI formats
- Configurable codec and quality
- Frame count tracking

## 🐛 Troubleshooting

### Camera Not Opening
```python
# Try different camera indices in config.json
"video": {
  "camera_index": 1  // Try 0, 1, 2, etc.
}
```

### Low FPS
- Enable frame resizing in config
- Use Haar Cascade method
- Reduce camera resolution

### No Faces Detected
- Ensure good lighting
- Adjust detection parameters
- Try different detection method
- Check camera focus

## 🎯 Use Cases

- **Security Systems** - Face detection and tracking
- **Attention Monitoring** - Blink detection for alertness
- **Photography** - Automatic face focusing
- **Research** - Computer vision experiments
- **Education** - Learning OpenCV and face detection
- **Privacy Tools** - Face blur functionality

## 🔒 Privacy

- All processing is done locally
- No data sent to external servers
- Optional face blur mode
- Recording only when explicitly enabled

## 📈 Performance Metrics

- **Haar Cascade**: 30-60 FPS (depends on resolution)
- **DNN Models**: 15-30 FPS (GPU recommended)
- **Memory Usage**: ~200-500 MB
- **CPU Usage**: 20-60% (single core)

## 🤝 Contributing

Suggestions and improvements are welcome! Areas for enhancement:
- Additional detection models
- More facial landmarks
- Emotion detection
- Age/gender estimation
- Multiple camera support
- GUI improvements

## 📝 License

This project is open source and available under the MIT License.

## 👨‍💻 Technical Details

### Dependencies
- **OpenCV**: Computer vision operations
- **NumPy**: Numerical computations
- **Python 3.7+**: Required runtime

### Architecture
- **Modular Design**: Separate classes for different detectors
- **Configuration System**: JSON-based settings
- **Utility Functions**: Reusable drawing and recording functions
- **Error Handling**: Graceful fallbacks and error messages

## 📚 References

- [OpenCV Documentation](https://docs.opencv.org/)
- [Haar Cascade Classifiers](https://docs.opencv.org/3.4/db/d28/tutorial_cascade_classifier.html)
- [DNN Face Detection](https://github.com/opencv/opencv/tree/master/samples/dnn)

---

**Developed with ❤️ using OpenCV and Python**
