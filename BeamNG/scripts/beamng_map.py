import cv2
import numpy as np

class BeamNGMap:
    """
    Top-down map visualization for BeamNG Drive
    
    Specifications:
    - Road width: 10 meters
    - Road length: 25 meters
    - Lane width: 5 meters
    - Map scale: pixels per meter
    """
    
    def __init__(self, map_scale=25):
        # BeamNG specifications
        self.road_width_m = 10.0
        self.road_length_m = 25.0
        self.lane_width_m = 5.0
        
        # Map settings
        self.map_scale = map_scale  # pixels per meter (increased for better accuracy)
        self.world_min_x, self.world_min_y = 0, 0
        self.world_max_x = self.road_width_m
        self.world_max_y = self.road_length_m
        
        # Map dimensions in pixels
        self.map_width = int(self.world_max_x * self.map_scale)
        self.map_height = int(self.world_max_y * self.map_scale)
        
        # Vehicle specifications (more realistic proportions for 10m road)
        self.car_length_m = 3  # Slightly smaller for better proportion
        self.car_width_m = 1.6   # Narrower for realistic road usage
        
        # Colors
        self.colors = {
            'background': (240, 240, 240),      # Light gray
            'road_surface': (80, 80, 80),       # Dark gray
            'lane_marking': (255, 255, 255),    # White
            'center_line': (255, 255, 0),       # Yellow
            'road_edge': (255, 255, 255),       # White
            'vehicle': (0, 0, 255),             # Red
            'grid': (200, 200, 200)             # Light gray
        }
    
    def world_to_map_px(self, x_m, y_m):
        """Convert world coordinates (meters) to map pixel coordinates"""
        px_x = int(x_m * self.map_scale)
        px_y = int(y_m * self.map_scale)
        return px_x, px_y
    
    def create_road_map(self):
        """Create the base road map with lane markings"""
        # Create blank map
        map_img = np.ones((self.map_height, self.map_width, 3), dtype=np.uint8)
        map_img[:] = self.colors['background']
        
        # Draw road surface
        cv2.rectangle(map_img, (0, 0), (self.map_width, self.map_height), 
                     self.colors['road_surface'], -1)
        
        # Draw road edges
        edge_thickness = 3
        cv2.line(map_img, (0, 0), (0, self.map_height), 
                self.colors['road_edge'], edge_thickness)  # Left edge
        cv2.line(map_img, (self.map_width-1, 0), (self.map_width-1, self.map_height), 
                self.colors['road_edge'], edge_thickness)  # Right edge
        
        # Draw lane markings
        self.draw_lane_markings(map_img)
        
        # Add distance markers
        self.draw_distance_markers(map_img)
        
        # Add road width annotation
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(map_img, f"{self.road_width_m}m wide", 
                   (10, 25), font, 0.6, (0, 0, 0), 2)
        cv2.putText(map_img, f"{self.road_length_m}m long", 
                   (10, 50), font, 0.6, (0, 0, 0), 2)
        
        return map_img
    
    def draw_lane_markings(self, map_img):
        """Draw lane markings on the road"""
        # Center line (yellow dashed)
        center_x = self.map_width // 2
        dash_length = int(2.0 * self.map_scale)  # 2m dashes
        gap_length = int(1.0 * self.map_scale)   # 1m gaps
        total_segment = dash_length + gap_length
        
        y = 0
        while y < self.map_height:
            y_end = min(y + dash_length, self.map_height)
            cv2.line(map_img, (center_x, y), (center_x, y_end), 
                    self.colors['center_line'], 3)
            y += total_segment
        
        # Lane boundaries (if needed for multi-lane roads)
        # For now, we have a single 10m wide road with 5m lanes
        # So center line divides it into two 5m lanes
    
    def draw_distance_markers(self, map_img):
        """Draw distance markers along the road"""
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.4
        
        # Draw markers every 5 meters
        for distance in range(0, int(self.road_length_m) + 1, 5):
            y_px = int(distance * self.map_scale)
            
            # Draw small tick marks
            cv2.line(map_img, (5, y_px), (15, y_px), (0, 0, 0), 2)
            cv2.line(map_img, (self.map_width-15, y_px), (self.map_width-5, y_px), (0, 0, 0), 2)
            
            # Add distance labels
            if distance % 10 == 0:  # Label every 10m
                cv2.putText(map_img, f"{distance}m", 
                           (20, y_px + 5), font, font_scale, (0, 0, 0), 1)
    
    def draw_vehicle(self, map_img, x_m, y_m, angle_rad=0.0, color=None, vehicle_id=None):
        """Draw a vehicle on the map"""
        if color is None:
            color = self.colors['vehicle']
        
        cx_px, cy_px = self.world_to_map_px(x_m, y_m)
        
        # Vehicle dimensions in pixels
        L = self.car_length_m * self.map_scale
        W = self.car_width_m * self.map_scale
        
        # Define vehicle corners relative to center
        corners = np.array([
            [-L/2, -W/2],  # Rear left
            [ L/2, -W/2],  # Front left
            [ L/2,  W/2],  # Front right
            [-L/2,  W/2],  # Rear right
        ], dtype=np.float32)
        
        # Apply rotation
        c, s = np.cos(angle_rad), np.sin(angle_rad)
        R = np.array([[c, -s], [s, c]], dtype=np.float32)
        rotated_corners = corners @ R.T
        
        # Translate to world position
        pts = rotated_corners + np.array([cx_px, cy_px])
        pts = pts.astype(np.int32)
        
        # Draw vehicle
        cv2.fillPoly(map_img, [pts], color)
        cv2.polylines(map_img, [pts], isClosed=True, color=(0, 0, 0), thickness=2)
        
        # Add vehicle ID if provided
        if vehicle_id is not None:
            cv2.putText(map_img, str(vehicle_id), 
                       (cx_px + 10, cy_px - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (255, 255, 255), 2)
        
        # Direction indicator removed - arrows now handled in detection visualization
    
    def draw_coordinate_grid(self, map_img):
        """Draw coordinate grid for reference"""
        grid_color = self.colors['grid']
        
        # Vertical grid lines (every 2 meters)
        for x_m in range(0, int(self.world_max_x) + 1, 2):
            x_px = int(x_m * self.map_scale)
            if x_px < self.map_width:
                cv2.line(map_img, (x_px, 0), (x_px, self.map_height), grid_color, 1)
        
        # Horizontal grid lines (every 5 meters)
        for y_m in range(0, int(self.world_max_y) + 1, 5):
            y_px = int(y_m * self.map_scale)
            if y_px < self.map_height:
                cv2.line(map_img, (0, y_px), (self.map_width, y_px), grid_color, 1)
    
    def add_info_panel(self, map_img, info_text):
        """Add information panel to the map"""
        panel_height = 80
        panel = np.ones((panel_height, self.map_width, 3), dtype=np.uint8) * 255
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        
        y_offset = 20
        for line in info_text:
            cv2.putText(panel, line, (10, y_offset), font, font_scale, (0, 0, 0), 1)
            y_offset += 20
        
        # Combine with map
        combined = np.vstack([panel, map_img])
        return combined
    
    def get_vehicle_colors(self, num_vehicles):
        """Get distinct colors for multiple vehicles"""
        colors = [
            (0, 0, 255),    # Red
            (0, 255, 0),    # Green
            (255, 0, 0),    # Blue
            (0, 255, 255),  # Yellow
            (255, 0, 255),  # Magenta
            (255, 255, 0),  # Cyan
            (128, 0, 128),  # Purple
            (255, 165, 0),  # Orange
        ]
        
        return colors[:num_vehicles] if num_vehicles <= len(colors) else colors

# Global instance
beamng_map = BeamNGMap()

def create_road_map():
    """Convenience function to create road map"""
    return beamng_map.create_road_map()

def draw_vehicle(map_img, x_m, y_m, angle_rad=0.0, color=None, vehicle_id=None):
    """Convenience function to draw vehicle"""
    beamng_map.draw_vehicle(map_img, x_m, y_m, angle_rad, color, vehicle_id)

def draw_coordinate_grid(map_img):
    """Convenience function to draw grid"""
    beamng_map.draw_coordinate_grid(map_img)

if __name__ == "__main__":
    # Test the map system
    print("Creating BeamNG test map...")
    
    # Create map
    map_img = create_road_map()
    
    # Add test vehicles
    draw_vehicle(map_img, 2.5, 5.0, 0.0, (0, 0, 255), 1)    # Red car in left lane
    draw_vehicle(map_img, 7.5, 10.0, 0.2, (0, 255, 0), 2)   # Green car in right lane
    draw_vehicle(map_img, 5.0, 15.0, -0.1, (255, 0, 0), 3)  # Blue car in center
    
    # Add grid
    draw_coordinate_grid(map_img)
    
    # Add info
    info = [
        f"BeamNG Road Map - {beamng_map.road_width_m}m x {beamng_map.road_length_m}m",
        f"Scale: {beamng_map.map_scale} pixels/meter",
        "Test vehicles positioned"
    ]
    final_map = beamng_map.add_info_panel(map_img, info)
    
    # Display
    cv2.imshow("BeamNG Test Map", final_map)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    print("Test map created successfully!")
