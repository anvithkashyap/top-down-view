import cv2
import numpy as np
import time
from video_capture import get_video_processor
from beamng_detection import detect_vehicles, get_vehicle_info
from beamng_homography import pixel_to_world
from beamng_map import create_road_map, draw_vehicle, draw_coordinate_grid, beamng_map
# Tracking imports removed - using direct detection only

class BeamNGProcessor:
    """
    Main processing system for BeamNG Drive videos
    Combines detection, homography, and mapping
    """
    
    def __init__(self, video_filename="beamng_video.mp4"):
        self.video_processor = get_video_processor(video_filename)
        self.show_grid = False
        self.show_detections = True
        self.paused = False
        self.current_frame_num = 0
        
        # Processing options
        self.enhance_detection = False  # Disabled for performance
        self.save_output = False
        self.output_writer = None
        self.skip_frames = 2  # Process every 3rd frame for speed
        self.use_tracking = False  # Disable vehicle tracking - use direct detection
        self.playback_delay = 1  # Fast playback
        
    def process_video(self):
        """Process the entire BeamNG video"""
        print("=" * 60)
        print("BEAMNG DRIVE VIDEO PROCESSOR")
        print("=" * 60)
        
        try:
            self.video_processor.load_video()
        except Exception as e:
            print(f"Error loading video: {e}")
            print("\nPlease place your BeamNG video file in:")
            print("BeamNG/videos/beamng_video.mp4")
            return
        
        print("Controls:")
        print("- SPACE: Pause/Resume")
        print("- 'g': Toggle coordinate grid")
        print("- 'd': Toggle detection visualization")
        print("- 'e': Toggle detection enhancement")
        print("- '+/-': Increase/Decrease playback speed")
        print("- 's': Save current frame")
        print("- 'r': Record output video")
        print("- LEFT/RIGHT: Navigate frames (when paused)")
        print("- 'q': Quit")
        print("=" * 60)
        
        # Setup output video if needed
        if self.save_output:
            self.setup_output_video()
        
        frame_count = 0
        processed_count = 0
        start_time = time.time()
        
        while True:
            if not self.paused:
                frame = self.video_processor.read_frame()
                if frame is None:
                    print("End of video reached")
                    break
                self.current_frame_num += 1
                
                # Skip frames for performance
                if frame_count % (self.skip_frames + 1) != 0:
                    frame_count += 1
                    continue
                    
            else:
                # Manual navigation when paused
                frame = self.video_processor.get_frame_at_position(self.current_frame_num)
                if frame is None:
                    break
            
            # Process frame
            processed_frame, map_frame = self.process_frame(frame)
            
            # Display results
            self.display_results(processed_frame, map_frame)
            
            # Save frame if recording
            if self.output_writer is not None and not self.paused:
                combined_frame = self.combine_frames(processed_frame, map_frame)
                self.output_writer.write(combined_frame)
            
            # Handle keyboard input with playback delay
            wait_time = self.playback_delay if not self.paused else 0
            key = cv2.waitKey(wait_time) & 0xFF
            if not self.handle_keyboard_input(key):
                break
            
            frame_count += 1
            processed_count += 1
            
            # Show processing stats
            if processed_count % 10 == 0 and not self.paused:
                elapsed = time.time() - start_time
                fps = processed_count / elapsed
                info = self.video_processor.get_current_frame_info()
                print(f"Processed {processed_count} frames | "
                      f"FPS: {fps:.1f} | "
                      f"Progress: {info['progress_percent']:.1f}%")
        
        self.cleanup()
    
    def process_frame(self, frame):
        """Process a single frame with tracking"""
        # Create visualization frame
        vis_frame = frame.copy()
        
        # Create road map
        map_canvas = create_road_map()
        
        # Add coordinate grid if enabled
        if self.show_grid:
            draw_coordinate_grid(map_canvas)
        
        # Use direct YOLO detection (no tracking)
        detections = detect_vehicles(frame, self.enhance_detection)
        
        # Process each detection
        vehicle_colors = beamng_map.get_vehicle_colors(len(detections))
        
        for i, detection in enumerate(detections):
            vehicle_info = get_vehicle_info(detection)
            
            # Convert to world coordinates
            world_x, world_y = pixel_to_world(vehicle_info['center_x'], vehicle_info['center_y'])
            
            if world_x is not None and world_y is not None:
                # Draw vehicle on map
                color = vehicle_colors[i] if i < len(vehicle_colors) else (0, 0, 255)
                draw_vehicle(map_canvas, world_x, world_y, vehicle_info['angle'], color, i+1)
                
                # Add position info to video frame
                if self.show_detections:
                    x1, y1, x2, y2 = vehicle_info['bbox']
                    
                    # Draw bounding box
                    cv2.rectangle(vis_frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    
                    # Add position text
                    pos_text = f"({world_x:.1f}m, {world_y:.1f}m)"
                    cv2.putText(vis_frame, pos_text, 
                               (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.5, color, 2)
                    
                    # Add vehicle ID
                    cv2.putText(vis_frame, f"V{i+1}", 
                               (int(x1), int(y1) - 30), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.6, color, 2)
        
        # Add info to map
        info_text = [
            f"Frame: {self.current_frame_num}",
            f"Vehicles: {len(detections)}",
            f"Enhancement: {'ON' if self.enhance_detection else 'OFF'}",
            f"Grid: {'ON' if self.show_grid else 'OFF'}"
        ]
        
        map_with_info = beamng_map.add_info_panel(map_canvas, info_text)
        
        return vis_frame, map_with_info
    
    
    def display_results(self, video_frame, map_frame):
        """Display processing results"""
        # Resize frames for display
        display_height = 600
        
        # Video frame
        h, w = video_frame.shape[:2]
        video_width = int(w * display_height / h)
        video_resized = cv2.resize(video_frame, (video_width, display_height))
        
        # Map frame
        map_h, map_w = map_frame.shape[:2]
        map_width = int(map_w * display_height / map_h)
        map_resized = cv2.resize(map_frame, (map_width, display_height))
        
        # Display
        cv2.imshow("BeamNG Video", video_resized)
        cv2.imshow("BeamNG Top-Down Map", map_resized)
    
    def combine_frames(self, video_frame, map_frame):
        """Combine video and map frames for output"""
        # Resize to same height
        target_height = 720
        
        # Video frame
        h, w = video_frame.shape[:2]
        video_width = int(w * target_height / h)
        video_resized = cv2.resize(video_frame, (video_width, target_height))
        
        # Map frame
        map_h, map_w = map_frame.shape[:2]
        map_width = int(map_w * target_height / map_h)
        map_resized = cv2.resize(map_frame, (map_width, target_height))
        
        # Combine horizontally
        combined = np.hstack([video_resized, map_resized])
        return combined
    
    def handle_keyboard_input(self, key):
        """Handle keyboard input"""
        if key == ord('q'):
            return False
        
        elif key == ord(' '):  # Space - pause/resume
            self.paused = not self.paused
            status = "PAUSED" if self.paused else "RESUMED"
            print(f"Video {status}")
        
        elif key == ord('g'):  # Toggle grid
            self.show_grid = not self.show_grid
            print(f"Coordinate grid: {'ON' if self.show_grid else 'OFF'}")
        
        elif key == ord('d'):  # Toggle detection visualization
            self.show_detections = not self.show_detections
            print(f"Detection visualization: {'ON' if self.show_detections else 'OFF'}")
        
        elif key == ord('e'):  # Toggle enhancement
            self.enhance_detection = not self.enhance_detection
            print(f"Detection enhancement: {'ON' if self.enhance_detection else 'OFF'}")
        
        
        elif key == ord('+') or key == ord('='):  # Increase speed
            self.playback_delay = max(10, self.playback_delay - 10)
            print(f"⚡ Playback speed increased (delay: {self.playback_delay}ms)")
        
        elif key == ord('-'):  # Decrease speed
            self.playback_delay = min(200, self.playback_delay + 10)
            print(f"🐌 Playback speed decreased (delay: {self.playback_delay}ms)")
        
        elif key == ord('s'):  # Save current frame
            self.save_current_frame()
        
        elif key == ord('r'):  # Toggle recording
            if self.output_writer is None:
                self.setup_output_video()
                print("Started recording output video")
            else:
                self.output_writer.release()
                self.output_writer = None
                print("Stopped recording output video")
        
        elif key == 83 and self.paused:  # Right arrow - next frame
            self.current_frame_num = min(self.current_frame_num + 1, 
                                       self.video_processor.total_frames - 1)
        
        elif key == 81 and self.paused:  # Left arrow - previous frame
            self.current_frame_num = max(self.current_frame_num - 1, 0)
        
        return True
    
    def save_current_frame(self):
        """Save current frame and map"""
        timestamp = int(time.time())
        
        # Get current frame
        frame = self.video_processor.get_frame_at_position(self.current_frame_num)
        if frame is not None:
            processed_frame, map_frame = self.process_frame(frame)
            
            # Save individual frames
            cv2.imwrite(f"beamng_frame_{timestamp}.jpg", processed_frame)
            cv2.imwrite(f"beamng_map_{timestamp}.jpg", map_frame)
            
            # Save combined frame
            combined = self.combine_frames(processed_frame, map_frame)
            cv2.imwrite(f"beamng_combined_{timestamp}.jpg", combined)
            
            print(f"Saved frames: beamng_*_{timestamp}.jpg")
    
    def setup_output_video(self):
        """Setup output video writer"""
        if self.output_writer is not None:
            return
        
        # Get sample frame to determine output size
        sample_frame = self.video_processor.get_frame_at_position(0)
        if sample_frame is not None:
            processed_frame, map_frame = self.process_frame(sample_frame)
            combined = self.combine_frames(processed_frame, map_frame)
            
            height, width = combined.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            
            timestamp = int(time.time())
            output_filename = f"beamng_output_{timestamp}.mp4"
            
            self.output_writer = cv2.VideoWriter(
                output_filename, fourcc, 30.0, (width, height)
            )
            
            print(f"Output video: {output_filename}")
    
    def cleanup(self):
        """Cleanup resources"""
        self.video_processor.release()
        
        if self.output_writer is not None:
            self.output_writer.release()
        
        cv2.destroyAllWindows()
        print("Processing complete!")

def main():
    """Main function"""
    import sys
    
    video_filename = "beamng_video.mp4"
    if len(sys.argv) > 1:
        video_filename = sys.argv[1]
    
    processor = BeamNGProcessor(video_filename)
    processor.process_video()

if __name__ == "__main__":
    main()
