import cv2
import numpy as np
from ultralytics import YOLO

class YOLOTracker:
    
    NUM_FRAMES = 299

    FRAME_WIDTH = 1920
    FRAME_HEIGHT = 1200

    def __init__(self, target_classes: tuple, model_path: str = "dataset/yolov8n.pt"):
        self._model = YOLO(model_path)
        self._target_classes = target_classes
        self._tracker = _ObjectIDTracker(iou_threshold=0.01, max_history=5, max_missed=5)

    # Tracks objects across all frames for the specified target classes, returns a dictionary where keys are class IDs and values are lists of np array positions
    def track_objects(self) -> dict:
        # Stores raw tracked object data
        objects_raw_data = {} 

        for i in range(self.NUM_FRAMES):
            frame = self._load_frame(i)
            if frame is None:
                continue

            # Detect objects and get resulting info
            results = self._model(frame, imgsz=1920, verbose=False)[0]
            
            current_frame_detections = []
            for box, conf, cls in zip(results.boxes.xyxy, results.boxes.conf, results.boxes.cls):
                if int(cls) in self._target_classes:
                    x1, y1, x2, y2 = box

                    # Store x1, y1, x2, y2, and the class ID for the tracker
                    current_frame_detections.append([x1.item(), y1.item(), x2.item(), y2.item(), int(cls)])

            # Convert to numpy array for the tracker
            current_frame_detections = np.array(current_frame_detections) if len(current_frame_detections) > 0 else np.empty((0,5))

            # Update internal tracker with current frame's detections
            # The tracker returns: [(x1, y1, x2, y2, cls, tracked_id), ...] for currently active tracks
            active_tracks_with_cls = self._tracker.update(current_frame_detections)

            for x1, y1, x2, y2, cls, tracked_id in active_tracks_with_cls:
                u, v = int(x1 + ((x2 - x1) / 2.0)), int(y1 + ((y2 - y1) / 2.0)) 

                # Store the (u,v) for the current frame for this tracked object
                if cls not in objects_raw_data:
                    objects_raw_data[cls] = {}
                if tracked_id not in objects_raw_data[cls]:
                    objects_raw_data[cls][tracked_id] = []
                objects_raw_data[cls][tracked_id].append((u, v))
            
            print(f"\t\t[Frame {i} of {self.NUM_FRAMES - 1}]", end='\r')

        # After processing all frames, sanitize and reformat the collected data
        return self._sanitize_and_reformat(objects_raw_data)
            
    def _load_frame(self, frame_index: int) -> np.ndarray:
        frame_path = f'dataset/rgb/left{frame_index:06d}.png'
        frame = cv2.imread(frame_path)
        return frame
    
    # Processes & reformats raw data into usable struct
    def _sanitize_and_reformat(self, objects_raw_data: dict) -> dict:
        reformatted = {}
        MIN_THRESHOLD = 20

        for class_id, unique_objects_by_id in objects_raw_data.items():
            sanitized_trajectories_for_class = []
            
            for tracked_id, positions_list in unique_objects_by_id.items():
                # Skip if no positions were recorded for this track or if # of entries is under threshold
                if not positions_list or len(positions_list) < MIN_THRESHOLD: 
                    continue

                # Creates an array of shape (N, 2) where N is the number of frames
                cleaned_positions = np.array(positions_list, dtype=np.int32)
                sanitized_trajectories_for_class.append(cleaned_positions)
            
            reformatted[class_id] = sanitized_trajectories_for_class
        return reformatted


# Simple intersection-over-union-based tracker to associate detections with IDs across frames
class _ObjectIDTracker:
    def __init__(self, iou_threshold=0.01, max_history=5, max_missed=5):
        self.next_id = 0
        self.tracks = {}  
        self.iou_threshold = iou_threshold
        self.max_history = max_history
        self.max_missed = max_missed

    # Calculates iou for two bounding boxes
    @staticmethod
    def iou(box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter_area = max(0, x2-x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = area1 + area2 - inter_area
        return inter_area / union_area if union_area > 0 else 0

    # Updates the tracker with new detections from the current frame
    # Returns a list of currently active tracks, each being [x1, y1, x2, y2, class_id, tracked_id]
    def update(self, detections: np.ndarray) -> list:
        updated_tracks = {}
        assigned_detections = set() # Keep track of detections that have been assigned to a track
        
        # 1. Try to match current detections with existing tracks
        for i, det in enumerate(detections):
            best_iou = 0
            best_tid = None
            # Iterate through existing tracks to find the best match
            for tid, info in self.tracks.items():
                # Consider recent history for matching, giving more weight to newer boxes
                for age, box_history in enumerate(reversed(info["boxes"])):
                    # box_history is [x1,y1,x2,y2,cls]
                    weight = 1 / (age + 1)                                      # Newer boxes (age=0) have higher weight
                    iou_score = self.iou(box_history[:4], det[:4]) * weight     # Compare bounding boxes only
                    if iou_score > best_iou:
                        best_iou = iou_score
                        best_tid = tid
            
            # If a good match is found, update the track
            if best_iou > self.iou_threshold:
                track_info = self.tracks[best_tid]
                track_info["boxes"].append(det)                                 # Append the full detection (bbox + class_id)
                if len(track_info["boxes"]) > self.max_history:
                    track_info["boxes"].pop(0)                                  # Remove oldest box if history limit exceeded
                track_info["missed"] = 0                                        # Reset missed count
                updated_tracks[best_tid] = track_info
                assigned_detections.add(i)                                      # Mark this detection as assigned

        # 2. Add unmatched detections as new tracks
        for i, det in enumerate(detections):
            if i not in assigned_detections:
                updated_tracks[self.next_id] = {
                    "boxes": [det],                                             # Start new track with the full detection
                    "missed": 0
                }
                self.next_id += 1

        # 3. Update missed count for tracks that weren’t matched in this frame
        for tid, info in self.tracks.items():
            if tid not in updated_tracks:                                       # If an old track was not updated by a new detection
                info["missed"] += 1
                if info["missed"] <= self.max_missed:
                    updated_tracks[tid] = info                                  # Keep the track alive if within missed limit

        self.tracks = updated_tracks                                            # Update the tracker's internal state
        
        # Return the latest bounding box, class ID, and tracked ID for all active tracks
        return [(list(info["boxes"][-1]) + [tid]) for tid, info in self.tracks.items()]
