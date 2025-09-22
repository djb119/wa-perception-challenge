# Single object tracker class using template matching & CSRT cv2 module
# User interfaces through track_center_uvs()

# Meant for objects such as the golf cart! Far more stable & reliable than YOLO-based detection, at least for what I've found

import cv2
import numpy as np

class SingleObjectTracker:
    NUM_FRAMES = 299

    FRAME_WIDTH = 1920
    FRAME_HEIGHT = 1200

    def __init__(self, mask_template_path: str, debug=False):
        self._tracker = None
        self._create_mask(mask_template_path)

    def _create_mask(self, maskPath):
        template = cv2.imread(maskPath, cv2.IMREAD_UNCHANGED)
        if template is None:
            raise FileNotFoundError(f"Mask not found at: {maskPath}")

        self.tmpl_height, self.tmpl_width = template.shape[:2]

        # Separate BGR and alpha mask, if image has one
        if template.shape[2] == 4:   # BGRA
            self.tmpl_bgr = template[:, :, :3]
            self.tmpl_mask = template[:, :, 3]
        else:
            self.tmpl_bgr = template
            self.tmpl_mask = None

        return None


    def _load_frame(self, frame_index: int) -> np.ndarray:
        frame_path = f'dataset/rgb/left{frame_index:06d}.png'
        frame = cv2.imread(frame_path)
        return frame
    
    # Initializes tracker based on first frame and returns detected bounding box
    def _initialize_tracker(self, first_frame: np.ndarray) -> tuple:
        
        # Frame & template both must be grayscale for template matching
        frame_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
        tmpl_gray = cv2.cvtColor(self.tmpl_bgr, cv2.COLOR_BGR2GRAY)

        # Use template matching to grab initial position
        result = cv2.matchTemplate(frame_gray, tmpl_gray, cv2.TM_CCOEFF_NORMED, mask=self.tmpl_mask)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        # Get bounding box from match
        x, y = max_loc
        initial_bbox = (x, y, self.tmpl_width, self.tmpl_height)

        # Create + initialize CSRT tracker
        self._tracker = cv2.TrackerCSRT_create()
        self._tracker.init(first_frame, initial_bbox)
        
        return initial_bbox

    # Tracks object over all frames & returns center points (u, v) 
    def track_center_uvs(self) -> np.ndarray:
        center_uvs = np.zeros((self.NUM_FRAMES, 2), dtype=int)

        first_frame = self._load_frame(0)
        self._initialize_tracker(first_frame)

        for i in range(self.NUM_FRAMES):
            frame = self._load_frame(i)
            if frame is None:
                # If frame is missing, mark as (0, 0)
                center_uvs[i] = (0, 0)
                continue

            success, bbox = self._tracker.update(frame)

            if success and bbox:
                x, y, w, h = [int(v) for v in bbox]
                u, v = int(x + (w / 2)), int(y + (h / 2))
                center_uvs[i] = (u, v)

            else:
                # If tracking fails, mark as (0, 0)
                center_uvs[i] = (0, 0)
            print(f"\t\t[Frame {i} of {self.NUM_FRAMES - 1}]", end='\r')
        
        return center_uvs