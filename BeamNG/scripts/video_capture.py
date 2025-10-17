import cv2
import numpy as np
import os

class VideoProcessor:
    """
    Video processing for BeamNG Drive footage
    Specifications:
    - Road width: 10 meters
    - Road length: 25 meters (from bottom of frame)
    - Camera height: 8 meters
    - Camera angle: 43.5 degrees
    - Lane width: 5 meters
    """
    
    def __init__(self, video_path):
        self.video_path = video_path
        self.cap = None
        self.frame_width = None
        self.frame_height = None
        self.fps = None
        self.total_frames = None
        
        # BeamNG specifications
        self.road_width_m = 10.0
        self.road_length_m = 25.0
        self.camera_height_m = 8.0
        self.camera_angle_deg = 43.5
        self.lane_width_m = 5.0
        
    def load_video(self):
        """Load video file and get properties"""
        if not os.path.exists(self.video_path):
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        
        self.cap = cv2.VideoCapture(self.video_path)
        
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video: {self.video_path}")
        
        # Get video properties
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Video loaded: {self.frame_width}x{self.frame_height} @ {self.fps:.1f}fps")
        print(f"Total frames: {self.total_frames}")
        print(f"Duration: {self.total_frames/self.fps:.1f} seconds")
        
        return True
    
    def read_frame(self):
        """Read next frame from video"""
        if self.cap is None:
            return None
        
        ret, frame = self.cap.read()
        if not ret:
            return None
        
        return frame
    
    def get_frame_at_time(self, time_seconds):
        """Get frame at specific time"""
        if self.cap is None:
            return None
        
        frame_number = int(time_seconds * self.fps)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        
        ret, frame = self.cap.read()
        return frame if ret else None
    
    def get_frame_at_position(self, frame_number):
        """Get frame at specific frame number"""
        if self.cap is None:
            return None
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        
        ret, frame = self.cap.read()
        return frame if ret else None
    
    def reset_video(self):
        """Reset video to beginning"""
        if self.cap is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    def get_current_frame_info(self):
        """Get current frame information"""
        if self.cap is None:
            return None
        
        current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        current_time = current_frame / self.fps if self.fps > 0 else 0
        
        return {
            'frame_number': current_frame,
            'time_seconds': current_time,
            'progress_percent': (current_frame / self.total_frames) * 100 if self.total_frames > 0 else 0
        }
    
    def crop_to_road_area(self, frame, roi_bounds=None):
        """
        Crop frame to focus on road area
        Default ROI based on typical BeamNG camera setup
        """
        if roi_bounds is None:
            # Default ROI for BeamNG (adjust based on your video)
            h, w = frame.shape[:2]
            roi_bounds = {
                'x1': int(w * 0.1),   # 10% from left
                'y1': int(h * 0.3),   # 30% from top (skip sky/horizon)
                'x2': int(w * 0.9),   # 90% from left
                'y2': int(h * 0.95)   # 95% from top (include road bottom)
            }
        
        x1, y1, x2, y2 = roi_bounds['x1'], roi_bounds['y1'], roi_bounds['x2'], roi_bounds['y2']
        return frame[y1:y2, x1:x2]
    
    def release(self):
        """Release video capture"""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

def get_video_processor(video_filename="beamng_video.mp4"):
    """
    Get video processor for BeamNG video
    Place your video file in the BeamNG/videos/ folder
    """
    video_path = os.path.join(os.path.dirname(__file__), "..", "videos", video_filename)
    return VideoProcessor(video_path)

# Test function
def test_video_loading():
    """Test video loading functionality"""
    print("BeamNG Video Processor Test")
    print("=" * 40)
    
    # List available videos
    videos_dir = os.path.join(os.path.dirname(__file__), "..", "videos")
    if os.path.exists(videos_dir):
        video_files = [f for f in os.listdir(videos_dir) if f.endswith(('.mp4', '.avi', '.mov', '.mkv'))]
        if video_files:
            print(f"Available videos in {videos_dir}:")
            for i, video in enumerate(video_files, 1):
                print(f"  {i}. {video}")
            
            # Try to load first video
            processor = get_video_processor(video_files[0])
            try:
                processor.load_video()
                
                # Test frame reading
                frame = processor.read_frame()
                if frame is not None:
                    print(f"Successfully read frame: {frame.shape}")
                    
                    # Test ROI cropping
                    cropped = processor.crop_to_road_area(frame)
                    print(f"Cropped frame: {cropped.shape}")
                else:
                    print("Failed to read frame")
                
                processor.release()
                
            except Exception as e:
                print(f"Error loading video: {e}")
        else:
            print(f"No video files found in {videos_dir}")
            print("Please place your BeamNG video file there.")
    else:
        print(f"Videos directory not found: {videos_dir}")
        print("Please create the directory and place your video file there.")

if __name__ == "__main__":
    test_video_loading()
