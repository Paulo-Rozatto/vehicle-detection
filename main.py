import cv2
import hydra
from omegaconf import DictConfig
from PIL import Image
from utils.track_logger import TrackLogger
from detectors.color_detectors import pick_color_detector


@hydra.main(config_path="configs", config_name="config", version_base=None)
def run(cfg: DictConfig):
    detector = hydra.utils.instantiate(cfg.detection)
    tracker = hydra.utils.instantiate(cfg.tracking)
    track_logger = TrackLogger(cfg)
    color_detector = pick_color_detector(cfg.color_estimator)
    frame_num = 0

    cap = cv2.VideoCapture(cfg.video_path)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_num += 1
        frame = cv2.resize(frame, (cfg.target_width, cfg.target_height))
        bgr = frame.copy()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detections = detector.detect(Image.fromarray(frame), score_threshold=cfg.detection_threshold)
        
        tracked_objects = tracker.update(detections)

        for obj in tracked_objects:
            x1, y1, x2, y2, track_id = map(int, obj)
            crop = frame[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            crop = frame[y1:y2, x1:x2]
            color_name, confidence = color_detector(crop, cfg.colors)

            track_logger.update(track_id, frame_num, color_name, confidence)
            
            if cfg.show:
                cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 255, 0), 1)
                cv2.putText(bgr, 
                        f"ID {track_id} {color_name} {confidence:.2f}", 
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 2)

        if cfg.show:
            cv2.imshow("Tracking", bgr)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    track_logger.save_to_csv()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run()
