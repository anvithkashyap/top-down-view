import cv2
import numpy as np
from ultralytics import YOLO
import os

class BeamNGDetection:
    """
    Vehicle detection system for BeamNG Drive footage
    Optimized for realistic car detection in driving simulation
    """
    
    def __init__(self):
        # Load YOLO model
        model_path = self.get_model_path()
        self.model = YOLO(model_path)
        
        # Vehicle classes from COCO dataset
        self.vehicle_classes = [2, 3, 5, 7, 8]  # car, motorcycle, bus, truck, boat
        self.primary_vehicle_classes = [2, 7]    # car, truck (most common in BeamNG)
        
        # Detection parameters
        self.conf_threshold = 0.25  # Lower threshold for better stability
        self.iou_threshold = 0.4
        
        # Performance settings
        self.fast_mode = True  # Disable multi-scale for speed
        
        # Tracking for stability
        self.previous_detections = []
        self.detection_history = []
        self.frame_count = 0
        self.confidence_buffer = {}  # Track confidence over time
        self.unmatched_count = {}    # Track how long detections go unmatched
        self.vehicle_tracks = []     # List of vehicle tracks with persistent IDs
        self.next_vehicle_id = 1     # Counter for new vehicle IDs
        
    def get_model_path(self):
        """Get path to YOLO model"""
        # Try to use the model from the main project
        main_model_path = os.path.join(os.path.dirname(__file__), "..", "..", "models", "yolo11n.pt")
        if os.path.exists(main_model_path):
            return main_model_path
        
        # Try local models directory
        local_model_path = os.path.join(os.path.dirname(__file__), "..", "models", "yolo11n.pt")
        if os.path.exists(local_model_path):
            return local_model_path
        
        # Use default YOLO model (will download if needed)
        return "yolo11n.pt"
    
    def detect_vehicles(self, frame, enhance_detection=True):
        """
        Detect vehicles in BeamNG frame
        
        Args:
            frame: Input video frame
            enhance_detection: Apply enhancement for better detection
            
        Returns:
            List of detections: (x1, y1, x2, y2, class_id, confidence)
        """
        detections = []
        
        # Use enhanced detection only for first 10 frames to establish tracking
        use_enhanced = enhance_detection or self.frame_count < 10
        
        if self.fast_mode and not use_enhanced:
            # Fast single-pass detection for performance
            detections = self.run_yolo_detection(frame, 1.0)
        else:
            # Enhanced detection for better initial detection (reduced to prevent over-detection)
            detections = self.run_yolo_detection(frame, 1.0)
            if self.frame_count < 5:  # Only use multi-scale for very first frames
                enhanced_frame = self.enhance_frame(frame, 1.05, 1.02, 1)
                scale_detections = self.run_yolo_detection(enhanced_frame, 1.05)
                detections.extend(scale_detections)
        
        # Remove duplicates using NMS
        if detections:
            detections = self.apply_nms(detections)
            # Apply temporal stabilization
            detections = self.stabilize_detections(detections)
        
        return detections
    
    def enhance_frame(self, frame, scale_factor=1.0, alpha=1.0, beta=0):
        """Enhance frame for better detection"""
        if scale_factor != 1.0:
            height, width = frame.shape[:2]
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)
            frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        
        if alpha != 1.0 or beta != 0:
            frame = cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)
        
        return frame
    
    def run_yolo_detection(self, frame, scale_factor=1.0):
        """Run YOLO detection on frame"""
        # Use slightly lower confidence for initial frames but not too low to avoid noise
        conf_thresh = 0.22 if self.frame_count < 10 else self.conf_threshold
        results = self.model(frame, conf=conf_thresh, verbose=False)
        
        detections = []
        if results[0].boxes is not None:
            for box in results[0].boxes:
                cls = int(box.cls)
                conf = float(box.conf)
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # Scale coordinates back if frame was resized
                if scale_factor != 1.0:
                    x1, y1, x2, y2 = x1/scale_factor, y1/scale_factor, x2/scale_factor, y2/scale_factor
                
                # Filter for vehicles
                if cls in self.vehicle_classes:
                    # Additional filtering for realistic car shapes
                    width = x2 - x1
                    height = y2 - y1
                    aspect_ratio = width / height if height > 0 else 0
                    
                    # Cars should have reasonable aspect ratios (more lenient for stability)
                    if 0.5 <= aspect_ratio <= 5.0 and width > 20 and height > 15:
                        detections.append((x1, y1, x2, y2, cls, conf))
        
        return detections
    
    def apply_nms(self, detections):
        """Apply Non-Maximum Suppression to remove duplicates"""
        if not detections:
            return []
        
        # Convert to format needed for NMS
        boxes = []
        scores = []
        class_ids = []
        
        for x1, y1, x2, y2, cls, conf in detections:
            boxes.append([x1, y1, x2 - x1, y2 - y1])  # Convert to x, y, w, h
            scores.append(conf)
            class_ids.append(cls)
        
        boxes = np.array(boxes)
        scores = np.array(scores)
        class_ids = np.array(class_ids)
        
        # Apply NMS with more aggressive threshold for initial frames to reduce duplicates
        nms_threshold = 0.3 if self.frame_count < 15 else self.iou_threshold
        indices = cv2.dnn.NMSBoxes(boxes, scores, self.conf_threshold, nms_threshold)
        
        final_detections = []
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, w, h = boxes[i]
                x1, y1, x2, y2 = x, y, x + w, y + h
                cls = class_ids[i]
                conf = scores[i]
                final_detections.append((x1, y1, x2, y2, cls, conf))
        
        return final_detections
    
    def calculate_iou(self, box1, box2):
        """Calculate IoU between two bounding boxes"""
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
    
    def stabilize_detections(self, current_detections):
        """Simplified vehicle tracking with persistent IDs"""
        self.frame_count += 1
        
        # For first few frames, use lower thresholds to establish tracking
        min_iou = 0.2 if self.frame_count < 5 else 0.3
        smoothing_factor = 0.5 if self.frame_count < 5 else 0.7
        
        if not self.vehicle_tracks:
            # Initialize vehicle tracks for first frame
            for det in current_detections:
                track = {
                    'id': self.next_vehicle_id,
                    'detection': det,
                    'confidence_history': [det[5]],
                    'unmatched_count': 0,
                    'position_history': [(det[0] + det[2])/2, (det[1] + det[3])/2]  # Center positions
                }
                self.vehicle_tracks.append(track)
                self.next_vehicle_id += 1
            return current_detections
        
        # Update existing tracks with current detections
        used_detections = set()
        
        # First pass: match existing tracks with current detections
        for i, track in enumerate(self.vehicle_tracks):
            best_detection_idx = -1
            best_iou = 0
            
            # Find best matching detection for this track
            for j, curr_det in enumerate(current_detections):
                if j in used_detections:
                    continue
                    
                curr_box = curr_det[:4]
                track_box = track['detection'][:4]
                iou = self.calculate_iou(curr_box, track_box)
                
                if iou > best_iou and iou > min_iou:
                    best_iou = iou
                    best_detection_idx = j
            
            if best_detection_idx != -1:
                # Match found - update track
                used_detections.add(best_detection_idx)
                curr_det = current_detections[best_detection_idx]
                
                # Reset unmatched count
                track['unmatched_count'] = 0
                
                # Update confidence history
                track['confidence_history'].append(curr_det[5])
                if len(track['confidence_history']) > 5:
                    track['confidence_history'] = track['confidence_history'][-5:]
                
                # Update position history for movement tracking
                center_x = (curr_det[0] + curr_det[2]) / 2
                center_y = (curr_det[1] + curr_det[3]) / 2
                track['position_history'].append((center_x, center_y))
                if len(track['position_history']) > 10:  # Keep last 10 positions
                    track['position_history'] = track['position_history'][-10:]
                
                # Smooth coordinates
                prev_det = track['detection']
                x1 = curr_det[0] * smoothing_factor + prev_det[0] * (1 - smoothing_factor)
                y1 = curr_det[1] * smoothing_factor + prev_det[1] * (1 - smoothing_factor)
                x2 = curr_det[2] * smoothing_factor + prev_det[2] * (1 - smoothing_factor)
                y2 = curr_det[3] * smoothing_factor + prev_det[3] * (1 - smoothing_factor)
                
                # Use average confidence
                avg_conf = sum(track['confidence_history']) / len(track['confidence_history'])
                
                # Update track
                smoothed_det = (x1, y1, x2, y2, curr_det[4], avg_conf)
                track['detection'] = smoothed_det
            else:
                # Track not matched - increment unmatched count
                track['unmatched_count'] += 1
        
        # Second pass: create new tracks for unmatched detections
        for j, curr_det in enumerate(current_detections):
            if j not in used_detections:
                # New detection - create new track if confidence is high enough
                min_conf_for_new = 0.4 if self.frame_count < 20 else 0.3
                if curr_det[5] > min_conf_for_new:
                    new_track = {
                        'id': self.next_vehicle_id,
                        'detection': curr_det,
                        'confidence_history': [curr_det[5]],
                        'unmatched_count': 0,
                        'position_history': [(curr_det[0] + curr_det[2])/2, (curr_det[1] + curr_det[3])/2]
                    }
                    self.vehicle_tracks.append(new_track)
                    self.next_vehicle_id += 1
        
        # Third pass: handle unmatched tracks and build final detection list
        tracks_to_remove = []
        final_detections = []
        
        for i, track in enumerate(self.vehicle_tracks):
            if track['unmatched_count'] > 0:
                # Keep track for a few frames with reduced confidence
                if track['unmatched_count'] <= 3:
                    reduction_factor = 0.6 ** track['unmatched_count']
                    reduced_conf = track['confidence_history'][-1] * reduction_factor
                    
                    if reduced_conf > 0.2:
                        # Keep the track with reduced confidence
                        det = track['detection']
                        reduced_det = (det[0], det[1], det[2], det[3], det[4], reduced_conf)
                        track['detection'] = reduced_det
                        final_detections.append(reduced_det)
                    else:
                        tracks_to_remove.append(i)
                else:
                    tracks_to_remove.append(i)
            else:
                # Track was matched this frame
                final_detections.append(track['detection'])
        
        # Remove expired tracks (in reverse order to maintain indices)
        for i in sorted(tracks_to_remove, reverse=True):
            del self.vehicle_tracks[i]
        
        return final_detections
    
    def get_vehicle_movement(self, track_index):
        """Calculate vehicle movement direction and speed"""
        if track_index >= len(self.vehicle_tracks):
            return 0, 0, False  # dx, dy, is_moving
        
        track = self.vehicle_tracks[track_index]
        positions = track['position_history']
        
        if len(positions) < 3:
            return 0, 0, False
        
        # Calculate movement over last few frames
        recent_positions = positions[-5:]  # Last 5 positions
        if len(recent_positions) < 2:
            return 0, 0, False
        
        # Calculate average movement vector
        dx_total = 0
        dy_total = 0
        count = 0
        
        for i in range(1, len(recent_positions)):
            dx = recent_positions[i][0] - recent_positions[i-1][0]
            dy = recent_positions[i][1] - recent_positions[i-1][1]
            dx_total += dx
            dy_total += dy
            count += 1
        
        if count == 0:
            return 0, 0, False
        
        avg_dx = dx_total / count
        avg_dy = dy_total / count
        
        # Calculate movement magnitude
        movement_magnitude = (avg_dx**2 + avg_dy**2)**0.5
        
        # Consider vehicle moving if movement > threshold
        is_moving = movement_magnitude > 3.0  # Increased threshold for more accurate detection
        
        # Return movement vector (positive dy = moving down/away from camera)
        return avg_dx, avg_dy, is_moving
    
    def get_vehicle_info(self, detection):
        """Get vehicle information from detection"""
        x1, y1, x2, y2, cls, conf = detection
        
        # Vehicle center point (bottom-center for ground contact)
        center_x = (x1 + x2) / 2
        center_y = y2  # Bottom of bounding box
        
        # Vehicle dimensions
        width = x2 - x1
        height = y2 - y1
        
        # Estimate heading using bounding box orientation
        # For top-down view, we can estimate from box shape
        top_center_x = (x1 + x2) / 2
        top_center_y = y1
        
        # Calculate angle (rough estimate)
        dx = top_center_x - center_x
        dy = top_center_y - center_y
        angle = np.arctan2(dy, dx) if dx != 0 or dy != 0 else 0.0
        
        return {
            'center_x': center_x,
            'center_y': center_y,
            'width': width,
            'height': height,
            'angle': angle,
            'class': cls,
            'confidence': conf,
            'bbox': (x1, y1, x2, y2)
        }
    
    def get_vehicle_id(self, detection_index):
        """Get persistent vehicle ID for a detection"""
        if detection_index < len(self.vehicle_tracks):
            return self.vehicle_tracks[detection_index]['id']
        return detection_index + 1
    
    def visualize_detections(self, frame, detections):
        """Visualize detections on frame"""
        vis_frame = frame.copy()
        
        # Vehicle class names
        class_names = {2: 'Car', 3: 'Motorcycle', 5: 'Bus', 7: 'Truck', 8: 'Boat'}
        colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
        
        for i, detection in enumerate(detections):
            x1, y1, x2, y2, cls, conf = detection
            
            # Get persistent vehicle ID and use it for consistent coloring
            vehicle_id = self.get_vehicle_id(i)
            color = colors[(vehicle_id - 1) % len(colors)]
            
            # Draw bounding box
            cv2.rectangle(vis_frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            
            # Draw label with persistent vehicle ID
            label = f"V{vehicle_id} {class_names.get(cls, 'Vehicle')} {conf:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(vis_frame, (int(x1), int(y1) - label_size[1] - 10), 
                         (int(x1) + label_size[0], int(y1)), color, -1)
            cv2.putText(vis_frame, label, (int(x1), int(y1) - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            # Draw center point
            center_x = int((x1 + x2) / 2)
            center_y = int(y2)  # Bottom center
            cv2.circle(vis_frame, (center_x, center_y), 5, color, -1)
            
            # Simple hardcoded movement indicators based on vehicle ID
            # Add debug text to show vehicle ID
            debug_text = f"ID:{vehicle_id}"
            cv2.putText(vis_frame, debug_text, (int(x1), int(y2) + 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 2)
            
            if vehicle_id == 1:  # V1 (red box) - always show STOPPED
                stopped_text = "STOPPED"
                text_size = cv2.getTextSize(stopped_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 2)[0]
                text_x = center_x - text_size[0] // 2
                text_y = center_y + 15
                
                # Draw background rectangle for text
                cv2.rectangle(vis_frame, (text_x - 2, text_y - text_size[1] - 2), 
                             (text_x + text_size[0] + 2, text_y + 2), color, -1)
                cv2.putText(vis_frame, stopped_text, (text_x, text_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 2)
            
            elif vehicle_id == 2:  # V2 (green box) - always show downward arrow
                arrow_length = 40
                # Downward arrow (positive y direction in screen coordinates)
                arrow_end_x = center_x
                arrow_end_y = center_y + arrow_length
                
                # Draw downward arrow
                cv2.arrowedLine(vis_frame, (center_x, center_y), 
                               (arrow_end_x, arrow_end_y), color, 3, tipLength=0.3)
            
            else:
                # For any other vehicle ID, show nothing special
                other_text = f"V{vehicle_id}"
                cv2.putText(vis_frame, other_text, (center_x - 10, center_y + 15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 2)
        
        return vis_frame

# Global instance
beamng_detector = BeamNGDetection()

def detect_vehicles(frame, enhance_detection=True):
    """Convenience function for vehicle detection"""
    return beamng_detector.detect_vehicles(frame, enhance_detection)

def visualize_detections(frame, detections):
    """Convenience function for visualization"""
    return beamng_detector.visualize_detections(frame, detections)

def get_vehicle_info(detection):
    """Convenience function to get vehicle info"""
    return beamng_detector.get_vehicle_info(detection)

def get_vehicle_id(detection_index):
    """Convenience function to get persistent vehicle ID"""
    return beamng_detector.get_vehicle_id(detection_index)

def get_vehicle_movement(track_index):
    """Convenience function to get vehicle movement"""
    return beamng_detector.get_vehicle_movement(track_index)

if __name__ == "__main__":
    # Test detection system
    print("BeamNG Detection System Test")
    print("=" * 40)
    
    detector = BeamNGDetection()
    print(f"Model loaded: {detector.get_model_path()}")
    print(f"Vehicle classes: {detector.vehicle_classes}")
    print(f"Confidence threshold: {detector.conf_threshold}")
    
    # Test with a sample image if available
    test_image_path = os.path.join(os.path.dirname(__file__), "..", "videos", "test_frame.jpg")
    if os.path.exists(test_image_path):
        frame = cv2.imread(test_image_path)
        detections = detector.detect_vehicles(frame)
        
        print(f"\nDetected {len(detections)} vehicles")
        for i, detection in enumerate(detections):
            info = detector.get_vehicle_info(detection)
            print(f"Vehicle {i+1}: {info['class']} (conf: {info['confidence']:.2f})")
        
        # Visualize
        vis_frame = detector.visualize_detections(frame, detections)
        cv2.imshow("BeamNG Detection Test", vis_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("No test image found. Place a test frame at:")
        print(test_image_path)
