# Quick Start Guide

## 🚀 Getting Started

### 1. First Run
```bash
python main.py
```

The application will:
- Create a default `config.json` file
- Initialize the camera
- Start detecting faces and eyes
- Display an interactive help menu

### 2. Basic Controls

**Essential Keys:**
- `Q` - Quit the application
- `H` - Hide/Show help menu
- `SPACE` - Pause video

**Capture:**
- `S` - Take screenshot (saved to `screenshots/`)
- `R` - Record video (saved to `recordings/`)

**Features:**
- `L` - Toggle landmark detection
- `B` - Toggle face blur (privacy mode)
- `C` - Reset blink counter

## 📊 What You'll See

### Information Panel (Top Left)
```
FPS: 30.5           ← Frame rate
Faces: 2            ← Number of detected faces
Blinks: 15          ← Total blinks counted
Process: 12.3ms     ← Processing time per frame
```

### Visual Indicators
- 🔵 **Blue boxes** = Detected faces
- 🟢 **Green circles** = Detected eyes
- 🟡 **Yellow dots** = Facial landmarks
- 🔴 **Red dot** (top right) = Recording active

## ⚙️ Quick Configuration

### Change Camera
Edit `config.json`:
```json
{
  "video": {
    "camera_index": 1  ← Try 0, 1, 2 for different cameras
  }
}
```

### Adjust Resolution
```json
{
  "video": {
    "width": 1920,
    "height": 1080
  }
}
```

### Change Detection Method
```json
{
  "detection": {
    "method": "haar"  ← Options: haar, dnn_caffe, dnn_tensorflow
  }
}
```

## 🎨 Customize Colors

```json
{
  "display": {
    "face_box_color": [255, 0, 0],    ← Blue (BGR format)
    "eye_box_color": [0, 255, 0],     ← Green
    "landmark_color": [0, 255, 255]   ← Yellow
  }
}
```

## 🐛 Common Issues

### Camera Won't Open
1. Check if another app is using the camera
2. Try different camera index (0, 1, 2)
3. Restart the application

### Low Performance
1. Enable frame resizing in config:
   ```json
   {
     "performance": {
       "resize_frame": true,
       "resize_width": 640
     }
   }
   ```
2. Use `haar` detection method (faster)
3. Lower camera resolution

### No Faces Detected
1. Ensure good lighting
2. Face the camera directly
3. Move closer to the camera
4. Check if camera is focused

## 📁 Output Files

### Screenshots
- Location: `screenshots/`
- Format: `screenshot_YYYYMMDD_HHMMSS.png`
- Contains: All visual overlays and information

### Recordings
- Location: `recordings/`
- Format: `recording_YYYYMMDD_HHMMSS.mp4`
- Contains: Full processed video with overlays

## 🎯 Best Practices

1. **Good Lighting**: Ensure adequate lighting for better detection
2. **Camera Position**: Keep face centered and 1-3 feet from camera
3. **Background**: Plain backgrounds work best
4. **Multiple Faces**: Works with multiple people simultaneously
5. **Performance**: Use Haar cascade for real-time performance

## 💡 Pro Tips

- Press `H` to hide controls for cleaner screenshots
- Use `B` to blur faces for privacy in recordings
- Toggle `L` to see facial feature points
- Monitor FPS to check performance
- Reset blink counter with `C` for new sessions

## 🔄 Reset Configuration

If you want to start fresh:
1. Delete `config.json`
2. Run `python main.py` again
3. Default settings will be recreated

## 📚 Learn More

See [README.md](README.md) for:
- Complete feature list
- Advanced configuration
- DNN model setup
- Architecture details
- Troubleshooting guide
