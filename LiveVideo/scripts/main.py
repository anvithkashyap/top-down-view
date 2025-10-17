import cv2
import numpy as np
from capture_camera import get_camera_feed, read_frame
from detection import detect_vehicles
from homography import pixel_to_world
from map_draw import MAP_W, MAP_H, create_road_map, draw_vehicle, draw_coordinate_grid, draw_polar_coordinates

cap = get_camera_feed()

print("Road Mapping System")
print("Road specifications: 6cm wide, 1cm center line dashes with 1cm gaps")
print("Press 'g' to toggle coordinate grid")
print("Press 'p' to toggle polar coordinates around vehicles")
print("Press 'q' to quit")

show_grid = False
show_polar = False

while True:
    frame = read_frame(cap)
    if frame is None:
        break

    # Detect vehicles
    detections = detect_vehicles(frame)

    # Create road map with accurate markings
    map_canvas = create_road_map()
    
    # Add coordinate grid if enabled
    if show_grid:
        draw_coordinate_grid(map_canvas)

    # Draw detected vehicles on map
    vehicle_positions = []  # Store vehicle positions for polar coordinates
    for x1, y1, x2, y2, cls in detections:
        # bottom-center of bbox
        cx = (x1 + x2) / 2
        cy = y2
        xw, yw = pixel_to_world(cx, cy)

        # approximate heading (optional)
        top_cx = (x1 + x2)/2
        top_cy = y1
        top_xw, top_yw = pixel_to_world(top_cx, top_cy)
        dx = top_xw - xw
        dy = top_yw - yw
        angle = np.arctan2(dy, dx)

        # Store vehicle position for polar coordinates
        vehicle_positions.append((xw, yw))

        # Draw vehicle on map (orange color to match real car)
        draw_vehicle(map_canvas, xw, yw, angle, color=(0, 165, 255))  # Orange in BGR
        
        # Add position info on camera view
        cv2.putText(frame, f"Pos: ({xw:.1f}, {yw:.1f})cm", 
                   (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Draw polar coordinates around each vehicle if enabled
    if show_polar:
        for xw, yw in vehicle_positions:
            draw_polar_coordinates(map_canvas, xw, yw)

    # Add info text to map
    cv2.putText(map_canvas, f"Vehicles: {len(detections)}", (10, MAP_H-20), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    cv2.imshow("Accurate Road Map", map_canvas)
    cv2.imshow("Camera View", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('g'):
        show_grid = not show_grid
        print(f"Coordinate grid: {'ON' if show_grid else 'OFF'}")
    elif key == ord('p'):
        show_polar = not show_polar
        print(f"Polar coordinates: {'ON' if show_polar else 'OFF'}")

cap.release()
cv2.destroyAllWindows()
