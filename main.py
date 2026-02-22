"""
Advanced Face and Eye Detection System
Features:
- Multiple detection methods (Haar Cascade, DNN)
- Eye blink detection
- Facial landmarks
- FPS counter
- Recording capability
- Screenshot capture
- Real-time statistics
"""

import cv2
import numpy as np
import time
import sys
from detector import FaceDetector, EyeDetector, LandmarkDetector, FPSCounter
from config import get_config
from utils import (
    draw_face_box, draw_eye_box, draw_landmarks, draw_info_panel,
    draw_controls_help, save_screenshot, blur_faces, resize_frame,
    VideoRecorder, create_directory, get_timestamp, calculate_processing_time
)


class FaceEyeDetectionApp:
    """Advanced Face and Eye Detection Application"""
    
    def __init__(self):
        """Initialize the application"""
        print("=" * 60)
        print("Advanced Face and Eye Detection System")
        print("=" * 60)
        
        # Load configuration
        self.config = get_config()
        
        # Initialize detectors
        print("\nInitializing detectors...")
        detection_method = self.config.get("detection", "method")
        confidence_threshold = self.config.get("detection", "confidence_threshold")
        
        self.face_detector = FaceDetector(
            method=detection_method,
            confidence_threshold=confidence_threshold
        )
        self.eye_detector = EyeDetector()
        self.landmark_detector = LandmarkDetector()
        
        # Initialize FPS counter
        self.fps_counter = FPSCounter()
        
        # Initialize video capture
        camera_index = self.config.get("video", "camera_index")
        print(f"\nOpening camera {camera_index}...")
        self.cap = cv2.VideoCapture(camera_index)
        
        if not self.cap.isOpened():
            print(f"✗ Error: Could not open camera {camera_index}")
            sys.exit(1)
        
        # Set camera properties
        width = self.config.get("video", "width")
        height = self.config.get("video", "height")
        fps = self.config.get("video", "fps")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        
        # Get actual camera properties
        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"✓ Camera initialized: {actual_width}x{actual_height}")
        
        # Application state
        self.running = True
        self.paused = False
        self.recording = False
        self.video_recorder = None
        self.show_help = True
        self.blur_faces_enabled = False
        self.show_landmarks = self.config.get("display", "show_landmarks")
        
        # Create output directories
        create_directory(self.config.get("screenshot", "save_directory"))
        create_directory(self.config.get("recording", "save_directory"))
        
        print("\n✓ Initialization complete!")
        print("\nPress 'H' to toggle controls help")
        print("=" * 60)
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Process a single frame
        
        Args:
            frame: Input frame
            
        Returns:
            Processed frame
        """
        start_time = time.time()
        
        # Resize frame if configured
        if self.config.get("performance", "resize_frame"):
            frame = resize_frame(frame, self.config.get("performance", "resize_width"))
        
        # Convert to grayscale for detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_detector.detect(frame, gray)
        
        # Process each face
        for i, face in enumerate(faces):
            x, y, w, h = face
            
            # Draw face bounding box
            face_color = tuple(self.config.get("display", "face_box_color"))
            thickness = self.config.get("display", "box_thickness")
            show_confidence = self.config.get("display", "show_confidence")
            
            label = f"Face {i+1}"
            draw_face_box(frame, face, face_color, thickness, label)
            
            # Detect eyes within face region
            roi_gray = gray[y:y+h, x:x+w]
            use_tree = self.config.get("detection", "use_eye_tree_cascade")
            eyes = self.eye_detector.detect(roi_gray, use_tree)
            
            # Draw eye bounding boxes
            eye_color = tuple(self.config.get("display", "eye_box_color"))
            for eye in eyes:
                draw_eye_box(frame, eye, (x, y), eye_color, thickness)
            
            # Detect blink
            if self.config.get("blink", "enabled"):
                self.eye_detector.detect_blink(eyes)
            
            # Detect and draw landmarks
            if self.show_landmarks and self.config.get("detection", "detect_landmarks"):
                landmarks = self.landmark_detector.detect_landmarks(gray, face)
                if landmarks:
                    landmark_color = tuple(self.config.get("display", "landmark_color"))
                    draw_landmarks(frame, landmarks, landmark_color)
        
        # Blur faces if enabled
        if self.blur_faces_enabled:
            blur_faces(frame, faces)
        
        # Calculate processing time
        processing_time = None
        if self.config.get("performance", "show_processing_time"):
            processing_time = calculate_processing_time(start_time)
        
        # Update FPS
        fps = self.fps_counter.update()
        
        # Draw information panel
        if self.config.get("display", "show_fps") or self.config.get("display", "show_face_count"):
            draw_info_panel(
                frame,
                fps=fps,
                face_count=len(faces),
                blink_count=self.eye_detector.total_blinks,
                recording=self.recording,
                processing_time=processing_time
            )
        
        # Draw controls help
        if self.show_help:
            draw_controls_help(frame)
        
        return frame
    
    def handle_key_press(self, key: int):
        """
        Handle keyboard input
        
        Args:
            key: Key code
        """
        # Quit
        if key == ord('q') or key == ord('Q'):
            self.running = False
        
        # Screenshot
        elif key == ord('s') or key == ord('S'):
            directory = self.config.get("screenshot", "save_directory")
            format = self.config.get("screenshot", "format")
            ret, frame = self.cap.read()
            if ret:
                processed_frame = self.process_frame(frame)
                save_screenshot(processed_frame, directory, format)
        
        # Toggle recording
        elif key == ord('r') or key == ord('R'):
            if not self.recording:
                # Start recording
                timestamp = get_timestamp()
                format = self.config.get("recording", "save_format")
                directory = self.config.get("recording", "save_directory")
                filename = f"{directory}/recording_{timestamp}.{format}"
                
                width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = self.fps_counter.update()
                codec = self.config.get("recording", "codec")
                
                self.video_recorder = VideoRecorder(filename, fps, (width, height), codec)
                self.recording = True
                print(f"✓ Recording started: {filename}")
            else:
                # Stop recording
                if self.video_recorder:
                    self.video_recorder.release()
                    self.video_recorder = None
                self.recording = False
                print("✓ Recording stopped")
        
        # Toggle help
        elif key == ord('h') or key == ord('H'):
            self.show_help = not self.show_help
        
        # Toggle blur faces
        elif key == ord('b') or key == ord('B'):
            self.blur_faces_enabled = not self.blur_faces_enabled
            status = "enabled" if self.blur_faces_enabled else "disabled"
            print(f"✓ Face blur {status}")
        
        # Toggle landmarks
        elif key == ord('l') or key == ord('L'):
            self.show_landmarks = not self.show_landmarks
            status = "enabled" if self.show_landmarks else "disabled"
            print(f"✓ Landmarks {status}")
        
        # Pause
        elif key == 32:  # Space bar
            self.paused = not self.paused
            status = "paused" if self.paused else "resumed"
            print(f"✓ Playback {status}")
        
        # Reset blink counter
        elif key == ord('c') or key == ord('C'):
            self.eye_detector.reset_blink_counter()
            print("✓ Blink counter reset")
    
    def run(self):
        """Main application loop"""
        window_name = 'Advanced Face & Eye Detection'
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        try:
            while self.running:
                if not self.paused:
                    ret, frame = self.cap.read()
                    
                    if not ret:
                        print("✗ Failed to grab frame")
                        break
                    
                    # Process frame
                    processed_frame = self.process_frame(frame)
                    
                    # Record if active
                    if self.recording and self.video_recorder:
                        self.video_recorder.write(processed_frame)
                    
                    # Display frame
                    cv2.imshow(window_name, processed_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key != 255:  # If any key is pressed
                    self.handle_key_press(key)
        
        except KeyboardInterrupt:
            print("\n✓ Application interrupted by user")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        print("\nCleaning up...")
        
        # Stop recording if active
        if self.recording and self.video_recorder:
            self.video_recorder.release()
        
        # Release camera
        self.cap.release()
        
        # Close windows
        cv2.destroyAllWindows()
        
        print("✓ Cleanup complete")
        print("=" * 60)


def main():
    """Main entry point"""
    try:
        app = FaceEyeDetectionApp()
        app.run()
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())