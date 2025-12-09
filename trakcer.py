import cv2
import numpy as np
from ultralytics import YOLO
import torch
from ByteTrack.yolox.tracker.byte_tracker import BYTETracker
from dataclasses import dataclass


@dataclass(frozen=True)
class TrackerArgs:
  track_thresh:float= 0.5
  track_buffer:int = 10
  match_thresh:float = 0.8
  aspect_ratio_thresh: float = 3.0
  min_box_area: float = 1.0
  mot20: bool = False 
model=YOLO("yolov8n.pt")
tacker_args = TrackerArgs()
tracker = BYTETracker(tacker_args)
COCO_CLASSES = model.names
MAX_LOST_FRAMES = 60  # Max frames to consider an object lost
EDGE_THRESHOLD = 0.1  # Percentage of the object's bounding box on the edge of the screen
IOU_THRESHOLD = 0.3  # Minimum IoU threshold for matching

COLORS = np.random.randint(0, 255, size=(len(COCO_CLASSES), 3), dtype="uint8")
# Adjust confidence threshold dynamically based on bounding box size
def dynamic_confidence_threshold(box, width, height):
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    confidence = float(box.conf[0])
    
    # Calculate the bounding box area and adjust the threshold if necessary
    box_area = (x2 - x1) * (y2 - y1)
    frame_area = width * height
    size_ratio = box_area / frame_area
    
    # If the object occupies more than 50% of the frame, consider it too close
    if size_ratio > 0.5:
        return False  # Ignore very large objects (too close or leaving the frame)
    elif size_ratio > 0.3:
        confidence_threshold = 0.25  # Slightly lower threshold for medium-sized objects
    else:
        confidence_threshold = 0.3  # Default threshold for smaller objects

    return confidence >= confidence_threshold



def compute_iou(boxes1, boxes2):
    """Compute the IoU (Intersection over Union) between two sets of bounding boxes."""
    iou = np.zeros((len(boxes1), len(boxes2)))

    for i, box1 in enumerate(boxes1):
        x1, y1, x2, y2 = box1
        area1 = (x2 - x1) * (y2 - y1)

        for j, box2 in enumerate(boxes2):
            x3, y3, x4, y4 = box2
            area2 = (x4 - x3) * (y4 - y3)

            inter_x1 = max(x1, x3)
            inter_y1 = max(y1, y3)
            inter_x2 = min(x2, x4)
            inter_y2 = min(y2, y4)

            inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
            union_area = area1 + area2 - inter_area

            iou[i, j] = inter_area / union_area if union_area > 0 else 0

    return iou

def compute_center_of_bbox(bbox):
    """
    Computes the center of the bounding box (x1, y1, x2, y2)
    """
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2, (y1 + y2) / 2  # Return center (cx, cy)

def match_detections_to_tracks(detections, tracks, class_ids, width, height):
    """
    Matches detected objects to tracked objects using IoU and center-based distance.
    Returns a dictionary mapping track_id -> class_id.
    """
    track_id_to_class = {}
    track_id_to_lost_frames = {}  # Dictionary to track how many frames an object has been lost

    if len(detections) == 0 or len(tracks) == 0:
        return track_id_to_class

    dets_array = np.array([det[:4] for det in detections])  # (x1, y1, x2, y2)
    tracks_array = np.array([track.tlwh for track in tracks])  # (x, y, w, h)

    # Convert from (x, y, w, h) to (x1, y1, x2, y2)
    tracks_array[:, 2:] += tracks_array[:, :2]

    # Compute IoU matrix
    iou_matrix = compute_iou(dets_array, tracks_array)

    # Calculate the centers of the detections and tracks
    dets_centers = [compute_center_of_bbox(det[:4]) for det in detections]
    tracks_centers = [compute_center_of_bbox(track.tlwh) for track in tracks]

    for track_idx, track in enumerate(tracks):
        best_match_idx = np.argmax(iou_matrix[:, track_idx])  # Best IoU match

        # If IoU is above the threshold and the center distance is not too large, match it
        if iou_matrix[best_match_idx, track_idx] > IOU_THRESHOLD:
            det_center = dets_centers[best_match_idx]
            track_center = tracks_centers[track_idx]

            # Calculate distance between track and detection centers
            distance = np.linalg.norm(np.array(track_center) - np.array(det_center))

            # Adjust confidence threshold based on distance
            adjusted_confidence = detections[best_match_idx][4]
            if distance > width * 0.5:  # If the object is far
                adjusted_confidence *= 1.5  # Allow a higher threshold for distant objects

            # For large objects, apply a more lenient classification
            bbox_width = detections[best_match_idx][2] - detections[best_match_idx][0]
            bbox_height = detections[best_match_idx][3] - detections[best_match_idx][1]
            bbox_area = bbox_width * bbox_height

            if bbox_area > 0.5 * width * height:  # Large object detected
                adjusted_confidence *= 0.8  # Lower confidence threshold for large objects

            # For objects that are too close and have small bounding boxes, apply fixed label if class history is available
            if adjusted_confidence > 0.3:  # Confidence threshold
                if track.track_id in track_id_to_class:
                    track_id_to_class[track.track_id] = track_id_to_class[track.track_id]  # Keep previous label
                else:
                    track_id_to_class[track.track_id] = class_ids[best_match_idx]
            else:
                track_id_to_class[track.track_id] = -1  # Low confidence, mark as unknown

            track_id_to_lost_frames[track.track_id] = 0  # Reset lost frame counter
        else:
            # If the object is mostly off-screen, mark as lost temporarily
            x1, y1, x2, y2 = track.tlwh
            if is_object_off_screen(x1, y1, x2, y2, width, height):
                track_id_to_class[track.track_id] = -1
                track_id_to_lost_frames[track.track_id] = track_id_to_lost_frames.get(track.track_id, 0) + 1

    # Handle lost objects: reset track if it's been lost for too many frames
    for track_id, lost_frames in track_id_to_lost_frames.items():
        if lost_frames > MAX_LOST_FRAMES:
            track_id_to_class[track_id] = -1  # Permanently lost

    return track_id_to_class

def is_object_off_screen(x1, y1, x2, y2, width, height, buffer_ratio=0.1):
    """
    Check if the object is mostly off-screen (i.e., outside the frame bounds with a buffer).
    """
    buffer_x = width * buffer_ratio
    buffer_y = height * buffer_ratio

    # Object is considered off-screen if it is mostly outside the frame
    return (
        x2 < buffer_x or  # Object is mostly to the left of the frame
        x1 > width - buffer_x or  # Object is mostly to the right of the frame
        y2 < buffer_y or  # Object is mostly above the frame
        y1 > height - buffer_y  # Object is mostly below the frame
    )


def is_object_in_central_region(bbox, width, height, central_ratio=0.7):
    """
    Check if the object's center is within the central region of the frame.
    """
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2  # Bounding box center

    # Define the central region boundaries
    central_width = width * central_ratio
    central_height = height * central_ratio
    left_bound = (width - central_width) / 2
    right_bound = width - left_bound
    top_bound = (height - central_height) / 2
    bottom_bound = height - top_bound

    # Check if the center is within the central region
    return left_bound <= cx <= right_bound and top_bound <= cy <= bottom_bound


def process_frame(frame):
    """
    Perform object detection and tracking on a single frame.
    """
    height, width, _ = frame.shape
    with torch.no_grad():
        results = model(frame)[0]

    dets = []
    class_ids = []

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        confidence = float(box.conf[0])
        class_id = int(box.cls[0])

        # Skip low-confidence detections
        if not dynamic_confidence_threshold(box, width, height):
            continue

        # Skip detections that are not in the central region
        if not is_object_in_central_region((x1, y1, x2, y2), width, height):
            continue

        dets.append([x1, y1, x2, y2, confidence])
        class_ids.append(class_id)

    if not dets:
        return []

    # Update the tracker
    dets_tensor = torch.tensor(dets, dtype=torch.float16)
    tracked_objects = tracker.update(dets_tensor, [height, width], [height, width])

    # Match detections to tracks and assign correct class IDs
    track_id_to_class = match_detections_to_tracks(dets, tracked_objects, class_ids, width, height)

    # Handle lost objects
    for track in tracked_objects:
        if track_id_to_class.get(track.track_id, -1) == -1:  # Lost object
            track.class_id = -1  # Mark as lost
        else:
            track.class_id = track_id_to_class.get(track.track_id, -1)

    return tracked_objects



def draw_tracked_objects(frame, tracked_objects):
    """
    Draws bounding boxes and tracking IDs on the frame.
    """
    for track in tracked_objects:
        tlwh = track.tlwh
        track_id = track.track_id
        x1, y1, w, h = map(int, tlwh)
        x2, y2 = x1 + w, y1 + h
        class_id = track.class_id if track.class_id != -1 else 0  # Default unknown

        class_name = COCO_CLASSES.get(class_id, "Unknown")

        color = [int(c) for c in COLORS[class_id % len(COLORS)]]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{class_name} ID:{track_id}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    return frame


def main():
    cap = cv2.VideoCapture("31967-389724733_tiny.mp4") # you can put 0 for webcam or 1 for external camera

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        tracked_objects = process_frame(frame)
        frame = draw_tracked_objects(frame, tracked_objects)

        cv2.imshow("YOLOv8 + BYTETracker", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()