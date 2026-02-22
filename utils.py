"""
Utility functions for Advanced Face and Eye Detection
"""

import cv2
import numpy as np
import os
from datetime import datetime
from typing import Tuple, List, Optional
import time


def create_directory(path: str):
    """
    Create directory if it doesn't exist
    
    Args:
        path: Directory path
    """
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"✓ Created directory: {path}")


def draw_face_box(frame: np.ndarray, 
                   face: Tuple[int, int, int, int],
                   color: Tuple[int, int, int] = (255, 0, 0),
                   thickness: int = 2,
                   label: Optional[str] = None,
                   confidence: Optional[float] = None):
    """
    Draw face bounding box with optional label
    
    Args:
        frame: Input frame
        face: Face coordinates (x, y, w, h)
        color: Box color in BGR
        thickness: Box line thickness
        label: Optional label text
        confidence: Optional confidence score
    """
    x, y, w, h = face
    
    # Draw rectangle
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
    
    # Draw label background and text
    if label or confidence is not None:
        text = label if label else ""
        if confidence is not None:
            conf_text = f" {confidence:.2%}"
            text = text + conf_text if text else conf_text[1:]
        
        # Calculate text size for background
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, font_thickness)
        
        # Draw background rectangle
        cv2.rectangle(frame, (x, y - text_h - 10), (x + text_w + 5, y), color, -1)
        
        # Draw text
        cv2.putText(frame, text, (x + 3, y - 5), font, font_scale, (255, 255, 255), font_thickness)


def draw_eye_box(frame: np.ndarray,
                  eye: Tuple[int, int, int, int],
                  face_offset: Tuple[int, int],
                  color: Tuple[int, int, int] = (0, 255, 0),
                  thickness: int = 2):
    """
    Draw eye bounding box
    
    Args:
        frame: Input frame
        eye: Eye coordinates relative to face (x, y, w, h)
        face_offset: Face position offset (x, y)
        color: Box color in BGR
        thickness: Box line thickness
    """
    ex, ey, ew, eh = eye
    fx, fy = face_offset
    
    # Draw circle instead of rectangle for better visualization
    center_x = fx + ex + ew // 2
    center_y = fy + ey + eh // 2
    radius = max(ew, eh) // 2
    
    cv2.circle(frame, (center_x, center_y), radius, color, thickness)


def draw_landmarks(frame: np.ndarray,
                    landmarks: dict,
                    color: Tuple[int, int, int] = (0, 255, 255),
                    radius: int = 3):
    """
    Draw facial landmarks
    
    Args:
        frame: Input frame
        landmarks: Dictionary with landmark coordinates
        color: Point color in BGR
        radius: Point radius
    """
    for name, (x, y) in landmarks.items():
        cv2.circle(frame, (x, y), radius, color, -1)
        
        # Draw label for each landmark
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, name.replace('_', ' ').title(), (x + 5, y - 5),
                   font, 0.3, color, 1)


def draw_info_panel(frame: np.ndarray,
                     fps: float,
                     face_count: int,
                     blink_count: int,
                     recording: bool = False,
                     processing_time: Optional[float] = None):
    """
    Draw information panel on frame
    
    Args:
        frame: Input frame
        fps: Current FPS
        face_count: Number of detected faces
        blink_count: Total blinks detected
        recording: Whether recording is active
        processing_time: Frame processing time in ms
    """
    h, w = frame.shape[:2]
    
    # Create semi-transparent overlay
    overlay = frame.copy()
    panel_height = 120 if processing_time else 100
    cv2.rectangle(overlay, (10, 10), (300, panel_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    # Draw text information
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    color = (255, 255, 255)
    
    y_offset = 35
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, y_offset), font, font_scale, color, thickness)
    
    y_offset += 25
    cv2.putText(frame, f"Faces: {face_count}", (20, y_offset), font, font_scale, color, thickness)
    
    y_offset += 25
    cv2.putText(frame, f"Blinks: {blink_count}", (20, y_offset), font, font_scale, color, thickness)
    
    if processing_time:
        y_offset += 25
        cv2.putText(frame, f"Process: {processing_time:.1f}ms", (20, y_offset), 
                   font, font_scale, color, thickness)
    
    # Recording indicator
    if recording:
        # Draw red circle indicator
        cv2.circle(frame, (w - 30, 30), 10, (0, 0, 255), -1)
        cv2.putText(frame, "REC", (w - 70, 35), font, 0.5, (0, 0, 255), 2)


def draw_controls_help(frame: np.ndarray):
    """
    Draw keyboard controls help on frame
    
    Args:
        frame: Input frame
    """
    h, w = frame.shape[:2]
    
    # Create semi-transparent overlay
    overlay = frame.copy()
    panel_width = 250
    panel_height = 200
    start_x = w - panel_width - 10
    cv2.rectangle(overlay, (start_x, h - panel_height - 10), (w - 10, h - 10), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    # Draw controls text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.4
    thickness = 1
    color = (255, 255, 255)
    
    controls = [
        "CONTROLS:",
        "Q - Quit",
        "S - Screenshot",
        "R - Start/Stop Recording",
        "H - Toggle Help",
        "B - Toggle Blur Faces",
        "L - Toggle Landmarks",
        "SPACE - Pause",
        "C - Reset Blink Counter"
    ]
    
    y_offset = h - panel_height
    for i, text in enumerate(controls):
        cv2.putText(frame, text, (start_x + 10, y_offset + 20 + i * 20),
                   font, font_scale, color, thickness)


def save_screenshot(frame: np.ndarray, directory: str = "screenshots", format: str = "png") -> str:
    """
    Save screenshot to file
    
    Args:
        frame: Frame to save
        directory: Save directory
        format: Image format (png, jpg)
        
    Returns:
        Path to saved file
    """
    create_directory(directory)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"screenshot_{timestamp}.{format}"
    filepath = os.path.join(directory, filename)
    
    cv2.imwrite(filepath, frame)
    print(f"✓ Screenshot saved: {filepath}")
    
    return filepath


def blur_faces(frame: np.ndarray, faces: List[Tuple[int, int, int, int]], blur_amount: int = 51):
    """
    Blur detected faces in frame
    
    Args:
        frame: Input frame
        faces: List of face bounding boxes
        blur_amount: Blur kernel size (must be odd)
    """
    for (x, y, w, h) in faces:
        # Ensure coordinates are within frame bounds
        y1, y2 = max(0, y), min(frame.shape[0], y + h)
        x1, x2 = max(0, x), min(frame.shape[1], x + w)
        
        # Extract face region
        face_region = frame[y1:y2, x1:x2]
        
        # Apply Gaussian blur
        if face_region.size > 0:
            blurred = cv2.GaussianBlur(face_region, (blur_amount, blur_amount), 30)
            frame[y1:y2, x1:x2] = blurred


def calculate_face_center(face: Tuple[int, int, int, int]) -> Tuple[int, int]:
    """
    Calculate center point of face
    
    Args:
        face: Face bounding box (x, y, w, h)
        
    Returns:
        Center coordinates (cx, cy)
    """
    x, y, w, h = face
    return (x + w // 2, y + h // 2)


def resize_frame(frame: np.ndarray, width: int = 640) -> np.ndarray:
    """
    Resize frame while maintaining aspect ratio
    
    Args:
        frame: Input frame
        width: Target width
        
    Returns:
        Resized frame
    """
    h, w = frame.shape[:2]
    ratio = width / w
    new_height = int(h * ratio)
    return cv2.resize(frame, (width, new_height))


class VideoRecorder:
    """Video recorder for saving processed frames"""
    
    def __init__(self, filename: str, fps: float, frame_size: Tuple[int, int], 
                 codec: str = 'mp4v'):
        """
        Initialize video recorder
        
        Args:
            filename: Output filename
            fps: Frames per second
            frame_size: Frame size (width, height)
            codec: Video codec
        """
        self.filename = filename
        fourcc = cv2.VideoWriter_fourcc(*codec)
        self.writer = cv2.VideoWriter(filename, fourcc, fps, frame_size)
        self.frame_count = 0
        
    def write(self, frame: np.ndarray):
        """Write frame to video"""
        self.writer.write(frame)
        self.frame_count += 1
    
    def release(self):
        """Release video writer"""
        self.writer.release()
        print(f"✓ Video saved: {self.filename} ({self.frame_count} frames)")


def get_timestamp() -> str:
    """Get formatted timestamp"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def calculate_processing_time(start_time: float) -> float:
    """
    Calculate processing time in milliseconds
    
    Args:
        start_time: Start time from time.time()
        
    Returns:
        Processing time in milliseconds
    """
    return (time.time() - start_time) * 1000
