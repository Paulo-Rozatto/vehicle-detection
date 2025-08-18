from libraries.sort import Sort

class SortTracker:
    def __init__(self, max_age=5, min_hits=2, iou_threshold=0.3):
        self.tracker = Sort(max_age=max_age, min_hits=min_hits, iou_threshold=iou_threshold)

    def update(self, detections):
        return self.tracker.update(detections)
