"""
Configuration settings for Advanced Face and Eye Detection
"""

import json
import os
from typing import Dict, Any


class Config:
    """Configuration manager for the application"""
    
    # Default configuration
    DEFAULT_CONFIG = {
        # Detection settings
        "detection": {
            "method": "haar",  # Options: haar, dnn_caffe, dnn_tensorflow
            "confidence_threshold": 0.5,
            "use_eye_tree_cascade": True,
            "detect_landmarks": True,
            "min_face_size": 30
        },
        
        # Video settings
        "video": {
            "camera_index": 0,
            "width": 1280,
            "height": 720,
            "fps": 30
        },
        
        # Display settings
        "display": {
            "show_fps": True,
            "show_blink_count": True,
            "show_face_count": True,
            "show_landmarks": True,
            "show_confidence": True,
            "face_box_color": [255, 0, 0],  # BGR: Blue
            "eye_box_color": [0, 255, 0],    # BGR: Green
            "landmark_color": [0, 255, 255], # BGR: Yellow
            "text_color": [255, 255, 255],   # BGR: White
            "box_thickness": 2
        },
        
        # Recording settings
        "recording": {
            "save_format": "mp4",  # Options: mp4, avi
            "codec": "mp4v",       # Options: mp4v, XVID
            "save_directory": "recordings"
        },
        
        # Screenshot settings
        "screenshot": {
            "save_directory": "screenshots",
            "format": "png"  # Options: png, jpg
        },
        
        # Performance settings
        "performance": {
            "resize_frame": False,
            "resize_width": 640,
            "blur_faces": False,
            "show_processing_time": True
        },
        
        # Blink detection settings
        "blink": {
            "enabled": True,
            "consecutive_frames": 2
        }
    }
    
    def __init__(self, config_file: str = "config.json"):
        """
        Initialize configuration
        
        Args:
            config_file: Path to configuration file
        """
        self.config_file = config_file
        self.config = self.DEFAULT_CONFIG.copy()
        self.load()
    
    def load(self):
        """Load configuration from file"""
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    loaded_config = json.load(f)
                    self._update_config(self.config, loaded_config)
                print(f"✓ Configuration loaded from {self.config_file}")
            except Exception as e:
                print(f"⚠ Error loading config: {e}. Using default configuration.")
        else:
            print(f"ℹ No config file found. Using default configuration.")
            self.save()
    
    def save(self):
        """Save current configuration to file"""
        try:
            with open(self.config_file, 'w') as f:
                json.dump(self.config, f, indent=4)
            print(f"✓ Configuration saved to {self.config_file}")
        except Exception as e:
            print(f"⚠ Error saving config: {e}")
    
    def _update_config(self, base: Dict, update: Dict):
        """Recursively update configuration"""
        for key, value in update.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._update_config(base[key], value)
            else:
                base[key] = value
    
    def get(self, *keys) -> Any:
        """
        Get configuration value by nested keys
        
        Args:
            *keys: Nested keys to access value
            
        Returns:
            Configuration value
        """
        value = self.config
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return None
        return value
    
    def set(self, *keys, value: Any):
        """
        Set configuration value by nested keys
        
        Args:
            *keys: Nested keys to access value
            value: Value to set
        """
        config = self.config
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
        config[keys[-1]] = value
    
    def reset(self):
        """Reset configuration to defaults"""
        self.config = self.DEFAULT_CONFIG.copy()
        self.save()
        print("✓ Configuration reset to defaults")


# Global configuration instance
_config_instance = None


def get_config() -> Config:
    """Get global configuration instance"""
    global _config_instance
    if _config_instance is None:
        _config_instance = Config()
    return _config_instance
