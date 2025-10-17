import cv2

# ROI coordinates for cropping to road area
# These coordinates define the rectangular region containing the road
# Calibrated coordinates from ROI selection
ROI_X1 = 398  # Left boundary
ROI_Y1 = 183  # Top boundary  
ROI_X2 = 1204  # Right boundary
ROI_Y2 = 648  # Bottom boundary

def get_camera_feed():
    # Use 0 for default webcam (MacBook)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera")
    return cap

def read_frame(cap, crop_to_road=True):
    ret, frame = cap.read()
    if not ret:
        return None
    
    if crop_to_road:
        # Crop frame to focus on road area
        cropped_frame = frame[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
        return cropped_frame
    
    return frame

def get_roi_bounds():
    """Return the ROI coordinates for reference"""
    return ROI_X1, ROI_Y1, ROI_X2, ROI_Y2

if __name__ == "__main__":
    cap = get_camera_feed()
    while True:
        frame = read_frame(cap)
        if frame is None:
            break
        cv2.imshow("Camera", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
