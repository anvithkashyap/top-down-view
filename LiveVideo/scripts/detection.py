from ultralytics import YOLO
import cv2
import numpy as np

# Load model
model = YOLO("../models/yolo11n.pt")

# COCO vehicle classes: cars, motorcycles, buses, trucks
VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck

# Simple tracking for stability
previous_detections = []
detection_history = []

def calculate_iou(box1, box2):
    """Calculate Intersection over Union (IoU) of two bounding boxes"""
    x1, y1, x2, y2 = box1
    x3, y3, x4, y4 = box2
    
    # Calculate intersection
    ix1, iy1 = max(x1, x3), max(y1, y3)
    ix2, iy2 = min(x2, x4), min(y2, y4)
    
    if ix1 >= ix2 or iy1 >= iy2:
        return 0.0
    
    intersection = (ix2 - ix1) * (iy2 - iy1)
    area1 = (x2 - x1) * (y2 - y1)
    area2 = (x4 - x3) * (y4 - y3)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0

def non_max_suppression(detections, iou_threshold=0.4):
    """Apply Non-Maximum Suppression to remove duplicate detections"""
    if not detections:
        return []
    
    # Sort by confidence (descending)
    detections.sort(key=lambda x: x[5], reverse=True)
    
    keep = []
    while detections:
        # Keep the detection with highest confidence
        current = detections.pop(0)
        keep.append(current)
        
        # Remove detections with high IoU overlap
        detections = [det for det in detections 
                     if calculate_iou(current[:4], det[:4]) < iou_threshold]
    
    return keep

def filter_valid_vehicles(detections):
    """Filter detections based on size and aspect ratio"""
    valid_detections = []
    
    for x1, y1, x2, y2, cls, conf in detections:
        width = x2 - x1
        height = y2 - y1
        aspect_ratio = width / height if height > 0 else 0
        area = width * height
        
        # Very lenient filtering to catch small distant cars
        if (width > 8 and height > 6 and      # Much smaller minimum size for distant cars
            0.2 < aspect_ratio < 8.0 and     # Wider aspect ratio range
            area > 50):                       # Much smaller minimum area
            valid_detections.append((x1, y1, x2, y2, cls, conf))
    
    return valid_detections

def stabilize_detections(current_detections, stability_threshold=0.3):
    """Stabilize detections using simple tracking"""
    global previous_detections, detection_history
    
    if not previous_detections:
        previous_detections = current_detections
        return current_detections
    
    stabilized = []
    
    # Match current detections with previous ones
    for curr_det in current_detections:
        curr_box = curr_det[:4]
        best_match = None
        best_iou = 0
        
        # Find best matching previous detection
        for prev_det in previous_detections:
            prev_box = prev_det[:4]
            iou = calculate_iou(curr_box, prev_box)
            
            if iou > best_iou and iou > stability_threshold:
                best_iou = iou
                best_match = prev_det
        
        if best_match:
            # Smooth the bounding box coordinates
            x1 = curr_det[0] * 0.7 + best_match[0] * 0.3
            y1 = curr_det[1] * 0.7 + best_match[1] * 0.3
            x2 = curr_det[2] * 0.7 + best_match[2] * 0.3
            y2 = curr_det[3] * 0.7 + best_match[3] * 0.3
            stabilized.append((x1, y1, x2, y2, curr_det[4], curr_det[5]))
        else:
            # New detection
            stabilized.append(curr_det)
    
    previous_detections = stabilized
    return stabilized

def detect_vehicles(frame, conf_threshold=0.15):
    """
    Optimized multi-vehicle detection with stability improvements
    """
    detections = []
    
    # Multi-scale detection for better accuracy, especially for small objects
    scales = [1.0, 1.2, 0.8]  # Original, larger for small objects, and smaller
    
    for scale in scales:
        if scale != 1.0:
            h, w = frame.shape[:2]
            scaled_frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        else:
            scaled_frame = frame
        
        # YOLO detection with multiple vehicle classes
        results = model(scaled_frame, conf=conf_threshold, verbose=False, 
                       classes=VEHICLE_CLASSES, iou=0.5)
        
        if results[0].boxes is not None:
            for box in results[0].boxes:
                cls = int(box.cls)
                conf = float(box.conf)
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # Scale back coordinates if needed
                if scale != 1.0:
                    x1, y1, x2, y2 = x1/scale, y1/scale, x2/scale, y2/scale
                
                # Accept vehicles with reasonable confidence
                if cls in VEHICLE_CLASSES and conf > conf_threshold:
                    detections.append((x1, y1, x2, y2, cls, conf))
    
    # Filter valid vehicles
    detections = filter_valid_vehicles(detections)
    
    # Apply Non-Maximum Suppression
    detections = non_max_suppression(detections, iou_threshold=0.4)
    
    # Stabilize detections for smoother tracking
    detections = stabilize_detections(detections, stability_threshold=0.3)
    
    # Return in original format (x1, y1, x2, y2, cls)
    return [(x1, y1, x2, y2, cls) for x1, y1, x2, y2, cls, *_ in detections]
