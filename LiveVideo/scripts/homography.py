import numpy as np
import cv2
from capture_camera import get_roi_bounds

# Get ROI bounds to adjust coordinates for cropped image
ROI_X1, ROI_Y1, ROI_X2, ROI_Y2 = get_roi_bounds()

# Original working calibration points
# These points correspond to corners of the road area in the cropped image
image_points = np.array([
    [100, 80],    # Top-left corner of road
    [706, 80],    # Top-right corner of road  
    [100, 385],   # Bottom-left corner of road
    [706, 385]    # Bottom-right corner of road
], dtype=np.float32)

# World coordinates in real-world units (centimeters)
# Road specifications: 6cm wide road, A4 paper length (29.7cm)
world_points = np.array([
    [0.0, 0.0],     # Top-left
    [6.0, 0.0],     # Top-right (6cm road width)
    [0.0, 29.7],    # Bottom-left (A4 paper length: 29.7cm)
    [6.0, 29.7]     # Bottom-right
], dtype=np.float32)

H, _ = cv2.findHomography(image_points, world_points)

def pixel_to_world(px, py):
    p = np.array([[[px, py]]], dtype=np.float32)
    w = cv2.perspectiveTransform(p, H)[0][0]
    return float(w[0]), float(w[1])
