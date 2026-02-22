"""
Advanced Face and Eye Detection Module
Supports multiple detection methods including Haar Cascades and DNN-based detection
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
import time


class FaceDetector:
    """Advanced face detector supporting multiple detection methods"""
    
    def __init__(self, method: str = "haar", confidence_threshold: float = 0.5):
        """
        Initialize face detector
        
        Args:
            method: Detection method - 'haar', 'dnn_caffe', or 'dnn_tensorflow'
            confidence_threshold: Minimum confidence for DNN detection (0.0 - 1.0)
        """
        self.method = method
        self.confidence_threshold = confidence_threshold
        
        if method == "haar":
            self.detector = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
        elif method == "dnn_caffe":
            # Load DNN face detector (Caffe model)
            prototxt = "models/deploy.prototxt"
            model = "models/res10_300x300_ssd_iter_140000.caffemodel"
            try:
                self.detector = cv2.dnn.readNetFromCaffe(prototxt, model)
                print(f"✓ Loaded Caffe DNN model")
            except:
                print(f"⚠ Caffe model not found, falling back to Haar Cascade")
                self.method = "haar"
                self.detector = cv2.CascadeClassifier(
                    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                )
        elif method == "dnn_tensorflow":
            # Load TensorFlow face detector
            model = "models/opencv_face_detector_uint8.pb"
            config = "models/opencv_face_detector.pbtxt"
            try:
                self.detector = cv2.dnn.readNetFromTensorflow(model, config)
                print(f"✓ Loaded TensorFlow DNN model")
            except:
                print(f"⚠ TensorFlow model not found, falling back to Haar Cascade")
                self.method = "haar"
                self.detector = cv2.CascadeClassifier(
                    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                )
    
    def detect(self, frame: np.ndarray, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in frame
        
        Args:
            frame: Original BGR frame
            gray: Grayscale frame
            
        Returns:
            List of face bounding boxes (x, y, w, h)
        """
        if self.method == "haar":
            return self._detect_haar(gray)
        else:
            return self._detect_dnn(frame)
    
    def _detect_haar(self, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using Haar Cascade"""
        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
    
    def _detect_dnn(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces using DNN"""
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0)
        )
        
        self.detector.setInput(blob)
        detections = self.detector.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > self.confidence_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x, y, x2, y2) = box.astype("int")
                
                # Ensure coordinates are within frame
                x, y = max(0, x), max(0, y)
                x2, y2 = min(w, x2), min(h, y2)
                
                faces.append((x, y, x2 - x, y2 - y))
        
        return faces


class EyeDetector:
    """Advanced eye detector with blink detection"""
    
    def __init__(self):
        """Initialize eye detector"""
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        self.eye_tree_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml'
        )
        
        # Blink detection parameters
        self.blink_threshold = 0.21
        self.blink_consecutive_frames = 2
        self.blink_counter = 0
        self.total_blinks = 0
        self.frames_without_eyes = 0
    
    def detect(self, roi_gray: np.ndarray, use_tree: bool = False) -> List[Tuple[int, int, int, int]]:
        """
        Detect eyes in region of interest
        
        Args:
            roi_gray: Grayscale ROI (face region)
            use_tree: Use tree-based cascade (better for eyeglasses)
            
        Returns:
            List of eye bounding boxes (x, y, w, h)
        """
        cascade = self.eye_tree_cascade if use_tree else self.eye_cascade
        
        eyes = cascade.detectMultiScale(
            roi_gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(20, 20)
        )
        
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in eyes]
    
    def compute_ear(self, eye_points: np.ndarray) -> float:
        """
        Compute Eye Aspect Ratio (EAR) for blink detection
        
        Args:
            eye_points: Array of eye landmark points
            
        Returns:
            Eye aspect ratio
        """
        # Compute euclidean distances
        vertical_1 = np.linalg.norm(eye_points[1] - eye_points[5])
        vertical_2 = np.linalg.norm(eye_points[2] - eye_points[4])
        horizontal = np.linalg.norm(eye_points[0] - eye_points[3])
        
        # Compute EAR
        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
        return ear
    
    def detect_blink(self, eyes: List[Tuple[int, int, int, int]]) -> bool:
        """
        Detect eye blinks based on eye detection
        
        Args:
            eyes: List of detected eyes
            
        Returns:
            True if blink detected
        """
        if len(eyes) < 2:
            self.frames_without_eyes += 1
            if self.frames_without_eyes >= self.blink_consecutive_frames:
                if self.blink_counter == 0:
                    self.blink_counter = 1
        else:
            self.frames_without_eyes = 0
            if self.blink_counter > 0:
                self.total_blinks += 1
                self.blink_counter = 0
                return True
        
        return False
    
    def reset_blink_counter(self):
        """Reset blink statistics"""
        self.total_blinks = 0
        self.blink_counter = 0
        self.frames_without_eyes = 0


class LandmarkDetector:
    """Facial landmark detector using dlib or alternative methods"""
    
    def __init__(self):
        """Initialize landmark detector"""
        # Using simple approximation with OpenCV
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
    
    def detect_landmarks(self, gray: np.ndarray, face: Tuple[int, int, int, int]) -> Optional[dict]:
        """
        Detect facial landmarks (simplified version)
        
        Args:
            gray: Grayscale frame
            face: Face bounding box (x, y, w, h)
            
        Returns:
            Dictionary with landmark coordinates
        """
        x, y, w, h = face
        
        # Simple landmark approximation
        landmarks = {
            'left_eye': (x + int(w * 0.3), y + int(h * 0.4)),
            'right_eye': (x + int(w * 0.7), y + int(h * 0.4)),
            'nose': (x + int(w * 0.5), y + int(h * 0.6)),
            'left_mouth': (x + int(w * 0.35), y + int(h * 0.8)),
            'right_mouth': (x + int(w * 0.65), y + int(h * 0.8)),
        }
        
        return landmarks


class FPSCounter:
    """FPS (Frames Per Second) counter"""
    
    def __init__(self, buffer_size: int = 30):
        """
        Initialize FPS counter
        
        Args:
            buffer_size: Number of frames to average
        """
        self.buffer_size = buffer_size
        self.frame_times = []
        self.last_time = time.time()
    
    def update(self) -> float:
        """
        Update FPS calculation
        
        Returns:
            Current FPS
        """
        current_time = time.time()
        delta = current_time - self.last_time
        self.last_time = current_time
        
        self.frame_times.append(delta)
        if len(self.frame_times) > self.buffer_size:
            self.frame_times.pop(0)
        
        if len(self.frame_times) > 0:
            avg_time = sum(self.frame_times) / len(self.frame_times)
            return 1.0 / avg_time if avg_time > 0 else 0.0
        
        return 0.0
