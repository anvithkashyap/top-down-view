import cv2
import numpy as np

# Road specifications (in cm)
ROAD_WIDTH_CM = 6.0        # Total road width
LANE_WIDTH_CM = 4.0        # Each lane is 4cm (but road is only 6cm total, so single lane)
ROAD_LENGTH_CM = 29.7      # A4 paper length
CENTER_LINE_LENGTH_CM = 1.0 # Center line dash length
CENTER_LINE_GAP_CM = 1.0   # Gap between center line dashes

# Map settings
MAP_SCALE = 20  # pixels per cm (increased for better detail)
WORLD_MIN_X, WORLD_MIN_Y = 0, 0
WORLD_MAX_X = ROAD_WIDTH_CM
WORLD_MAX_Y = ROAD_LENGTH_CM

MAP_W = int(WORLD_MAX_X * MAP_SCALE)  # Width in pixels
MAP_H = int(WORLD_MAX_Y * MAP_SCALE)  # Height in pixels

# Vehicle specifications (scaled for better visualization)
CAR_LENGTH_CM = 3.0  # Scaled down for better map visualization
CAR_WIDTH_CM = 1.5   # Scaled down for better map visualization

def world_to_map_px(x_cm, y_cm):
    """Convert world coordinates (cm) to map pixel coordinates"""
    px_x = int(x_cm * MAP_SCALE)
    px_y = int(y_cm * MAP_SCALE)
    return px_x, px_y

def create_road_map():
    """Create a blank map with road markings"""
    # Create blank map (light gray background)
    map_img = np.ones((MAP_H, MAP_W, 3), dtype=np.uint8) * 240
    
    # Draw road surface (darker gray)
    road_color = (180, 180, 180)
    cv2.rectangle(map_img, (0, 0), (MAP_W, MAP_H), road_color, -1)
    
    # Draw road edges (white lines)
    edge_color = (255, 255, 255)
    cv2.line(map_img, (0, 0), (0, MAP_H), edge_color, 2)  # Left edge
    cv2.line(map_img, (MAP_W-1, 0), (MAP_W-1, MAP_H), edge_color, 2)  # Right edge
    
    # Draw center line dashes (yellow)
    center_x = MAP_W // 2
    center_color = (0, 255, 255)  # Yellow in BGR
    
    # Calculate dash positions
    dash_length_px = int(CENTER_LINE_LENGTH_CM * MAP_SCALE)
    gap_length_px = int(CENTER_LINE_GAP_CM * MAP_SCALE)
    total_segment = dash_length_px + gap_length_px
    
    y = 0
    while y < MAP_H:
        y_end = min(y + dash_length_px, MAP_H)
        cv2.line(map_img, (center_x, y), (center_x, y_end), center_color, 2)
        y += total_segment
    
    # Add measurement annotations
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.4
    font_color = (0, 0, 0)  # Black
    
    # Road width annotation
    cv2.putText(map_img, f"{ROAD_WIDTH_CM}cm", (5, 20), font, font_scale, font_color, 1)
    
    return map_img

def draw_vehicle(map_img, x_cm, y_cm, angle_rad=0.0, color=(0, 0, 255)):
    """Draw a vehicle on the map with accurate positioning and orientation"""
    cx_px, cy_px = world_to_map_px(x_cm, y_cm)
    
    # Vehicle dimensions in pixels
    L = CAR_LENGTH_CM * MAP_SCALE
    W = CAR_WIDTH_CM * MAP_SCALE
    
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
    
    # Draw vehicle outline only (simple style)
    cv2.polylines(map_img, [pts], isClosed=True, color=color, thickness=2)

def draw_coordinate_grid(map_img):
    """Draw coordinate grid for reference"""
    grid_color = (200, 200, 200)
    
    # Vertical grid lines (every cm)
    for x_cm in range(0, int(WORLD_MAX_X) + 1):
        x_px = int(x_cm * MAP_SCALE)
        if x_px < MAP_W:
            cv2.line(map_img, (x_px, 0), (x_px, MAP_H), grid_color, 1)
    
    # Horizontal grid lines (every 5cm)
    for y_cm in range(0, int(WORLD_MAX_Y) + 1, 5):
        y_px = int(y_cm * MAP_SCALE)
        if y_px < MAP_H:
            cv2.line(map_img, (0, y_px), (MAP_W, y_px), grid_color, 1)

def draw_polar_coordinates(map_img, center_x_cm, center_y_cm, max_radius_cm=3.2):
    """Draw polar coordinate system centered on a vehicle"""
    center_px = world_to_map_px(center_x_cm, center_y_cm)
    
    # Polar grid colors
    circle_color = (150, 100, 255)  # Light purple for circles
    ray_color = (180, 120, 255)     # Lighter purple for rays
    
    # Draw concentric circles (every 1cm radius)
    for radius_cm in np.arange(1.0, max_radius_cm + 0.5, 1.0):
        radius_px = int(radius_cm * MAP_SCALE)
        cv2.circle(map_img, center_px, radius_px, circle_color, 1)
        
        # Add radius labels
        label_x = center_px[0] + radius_px - 10
        label_y = center_px[1] - 5
        if 0 <= label_x < MAP_W and 0 <= label_y < MAP_H:
            cv2.putText(map_img, f"{radius_cm:.0f}", (label_x, label_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, circle_color, 1)
    
    # Draw radial lines (every 30 degrees)
    for angle_deg in range(0, 360, 30):
        angle_rad = np.radians(angle_deg)
        end_x = center_px[0] + int(max_radius_cm * MAP_SCALE * np.cos(angle_rad))
        end_y = center_px[1] + int(max_radius_cm * MAP_SCALE * np.sin(angle_rad))
        
        # Only draw if within map bounds
        if (0 <= end_x < MAP_W and 0 <= end_y < MAP_H and
            0 <= center_px[0] < MAP_W and 0 <= center_px[1] < MAP_H):
            cv2.line(map_img, center_px, (end_x, end_y), ray_color, 1)
            
            # Add angle labels at the edge
            label_x = center_px[0] + int((max_radius_cm - 0.5) * MAP_SCALE * np.cos(angle_rad))
            label_y = center_px[1] + int((max_radius_cm - 0.5) * MAP_SCALE * np.sin(angle_rad))
            if 0 <= label_x < MAP_W and 0 <= label_y < MAP_H:
                cv2.putText(map_img, f"{angle_deg}°", (label_x - 10, label_y + 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.25, ray_color, 1)
    
    # Draw center point
    cv2.circle(map_img, center_px, 3, (255, 0, 255), -1)  # Magenta center point
