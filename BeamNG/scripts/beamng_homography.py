import numpy as np
import cv2
import math

class BeamNGHomography:
    """
    Homography transformation for BeamNG Drive footage
    
    Specifications:
    - Road width: 10 meters
    - Road length: 25 meters (from bottom of frame)
    - Camera height: 8 meters
    - Camera angle: 43.5 degrees
    - Lane width: 5 meters
    """
    
    def __init__(self):
        # BeamNG specifications
        self.road_width_m = 10.0
        self.road_length_m = 25.0
        self.camera_height_m = 8.0
        self.camera_angle_deg = 43.5
        self.lane_width_m = 5.0
        
        # Calibrated image points from user calibration
        # Updated from your successful calibration
        self.image_points = np.array([
    [900, 361],    # Top-left corner
    [1009, 360],    # Top-right corner
    [415, 1074],    # Bottom-left corner
    [1260, 1067],    # Bottom-right corner
], dtype=np.float32)
        
        # World coordinates in meters
        self.world_points = np.array([
            [0.0, 0.0],                    # Top-left (road start)
            [self.road_width_m, 0.0],      # Top-right (10m road width)
            [0.0, self.road_length_m],     # Bottom-left (25m road length)
            [self.road_width_m, self.road_length_m]  # Bottom-right
        ], dtype=np.float32)
        
        # Homography matrix
        self.H = None
        self.calculate_homography()
    
    def calculate_homography(self):
        """Calculate homography matrix from image and world points"""
        self.H, _ = cv2.findHomography(self.image_points, self.world_points)
    
    def update_calibration(self, image_points):
        """Update calibration with new image points"""
        self.image_points = np.array(image_points, dtype=np.float32)
        self.calculate_homography()
    
    def pixel_to_world(self, px, py):
        """Convert pixel coordinates to world coordinates (meters)"""
        if self.H is None:
            return None, None
        
        point = np.array([[[px, py]]], dtype=np.float32)
        world_coord = cv2.perspectiveTransform(point, self.H)[0][0]
        return float(world_coord[0]), float(world_coord[1])
    
    def world_to_pixel(self, x_m, y_m):
        """Convert world coordinates to pixel coordinates"""
        if self.H is None:
            return None, None
        
        # Inverse homography
        H_inv = np.linalg.inv(self.H)
        point = np.array([[[x_m, y_m]]], dtype=np.float32)
        pixel_coord = cv2.perspectiveTransform(point, H_inv)[0][0]
        return int(pixel_coord[0]), int(pixel_coord[1])
    
    def calculate_theoretical_points(self, frame_width, frame_height):
        """
        Calculate theoretical image points based on camera specifications
        This provides a starting estimate for calibration
        """
        # Convert camera angle to radians
        angle_rad = math.radians(self.camera_angle_deg)
        
        # Calculate distances based on camera geometry
        # Distance to road start (horizon line)
        horizon_distance = self.camera_height_m / math.tan(angle_rad)
        
        # Distance to road end (bottom of frame)
        road_end_distance = horizon_distance + self.road_length_m
        
        # Perspective scaling factors
        horizon_scale = self.camera_height_m / horizon_distance
        bottom_scale = self.camera_height_m / road_end_distance
        
        # Estimate image points (these are rough estimates)
        center_x = frame_width // 2
        
        # Horizon line (top of road)
        horizon_y = int(frame_height * 0.4)  # Typically around 40% down
        road_width_px_top = int(frame_width * 0.3 * horizon_scale)  # Narrower at horizon
        
        # Bottom of frame
        bottom_y = int(frame_height * 0.9)  # Near bottom
        road_width_px_bottom = int(frame_width * 0.6 * bottom_scale)  # Wider at bottom
        
        theoretical_points = np.array([
            [center_x - road_width_px_top//2, horizon_y],      # Top-left
            [center_x + road_width_px_top//2, horizon_y],      # Top-right
            [center_x - road_width_px_bottom//2, bottom_y],    # Bottom-left
            [center_x + road_width_px_bottom//2, bottom_y]     # Bottom-right
        ], dtype=np.float32)
        
        return theoretical_points
    
    def get_lane_boundaries_pixels(self, frame_width, frame_height):
        """Get pixel coordinates for lane boundaries"""
        # Lane boundaries in world coordinates
        left_lane = self.lane_width_m / 2  # 2.5m from left edge
        right_lane = self.road_width_m - (self.lane_width_m / 2)  # 7.5m from left edge
        center_line = self.road_width_m / 2  # 5m from left edge
        
        lane_points = []
        
        # Calculate points along the road length
        for y_world in np.linspace(0, self.road_length_m, 10):
            # Left lane boundary
            left_px, left_py = self.world_to_pixel(left_lane, y_world)
            if left_px is not None:
                lane_points.append(('left_lane', left_px, left_py))
            
            # Center line
            center_px, center_py = self.world_to_pixel(center_line, y_world)
            if center_px is not None:
                lane_points.append(('center', center_px, center_py))
            
            # Right lane boundary
            right_px, right_py = self.world_to_pixel(right_lane, y_world)
            if right_px is not None:
                lane_points.append(('right_lane', right_px, right_py))
        
        return lane_points
    
    def verify_calibration(self):
        """Verify calibration by checking corner transformations"""
        print("BeamNG Homography Calibration Verification:")
        print("=" * 50)
        
        labels = ["Top-left", "Top-right", "Bottom-left", "Bottom-right"]
        
        for i, (px, py) in enumerate(self.image_points):
            world_x, world_y = self.pixel_to_world(px, py)
            expected_x, expected_y = self.world_points[i]
            
            print(f"{labels[i]}:")
            print(f"  Pixel: ({px:.0f}, {py:.0f})")
            print(f"  World: ({world_x:.2f}m, {world_y:.2f}m)")
            print(f"  Expected: ({expected_x:.2f}m, {expected_y:.2f}m)")
            print(f"  Error: ({abs(world_x-expected_x):.2f}m, {abs(world_y-expected_y):.2f}m)")
            print()
        
        # Test center point
        center_px = (self.image_points[0][0] + self.image_points[1][0]) / 2
        center_py = (self.image_points[0][1] + self.image_points[2][1]) / 2
        center_world_x, center_world_y = self.pixel_to_world(center_px, center_py)
        
        print(f"Road center test:")
        print(f"  Pixel: ({center_px:.0f}, {center_py:.0f})")
        print(f"  World: ({center_world_x:.2f}m, {center_world_y:.2f}m)")
        print(f"  Expected: (5.0m, 12.5m)")

# Global instance
beamng_homography = BeamNGHomography()

def pixel_to_world(px, py):
    """Convenience function for pixel to world conversion"""
    return beamng_homography.pixel_to_world(px, py)

def world_to_pixel(x_m, y_m):
    """Convenience function for world to pixel conversion"""
    return beamng_homography.world_to_pixel(x_m, y_m)

def update_calibration(image_points):
    """Update homography calibration"""
    beamng_homography.update_calibration(image_points)

if __name__ == "__main__":
    # Test the homography system
    homography = BeamNGHomography()
    
    # Test with theoretical points for 1920x1080 video
    theoretical = homography.calculate_theoretical_points(1920, 1080)
    print("Theoretical calibration points for 1920x1080:")
    for i, (x, y) in enumerate(theoretical):
        labels = ["Top-left", "Top-right", "Bottom-left", "Bottom-right"]
        print(f"{labels[i]}: ({x:.0f}, {y:.0f})")
    
    print("\nUpdate homography with these points and run verification...")
    homography.update_calibration(theoretical)
    homography.verify_calibration()
