import os
import cv2
import json
import hydra
from omegaconf import DictConfig
from PIL import Image
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# from fastercnn import FasterRCNNDetector


@hydra.main(config_path="configs", config_name="config", version_base=None)
def evaluate(cfg: DictConfig):
    # === Carregar detector via configs Hydra ===
    detector = hydra.utils.instantiate(cfg.detection)

    annotation_file = "./data/vehicle/Apply_Grayscale/Apply_Grayscale/Vehicles_Detection.v9i.coco/test/_annotations.coco.json"
    img_dir = "./data/vehicle/Apply_Grayscale/Apply_Grayscale/Vehicles_Detection.v9i.coco/test/"

    coco_gt = COCO(annotation_file)
    results = []

    detector_id_to_category = {
        3: 2,  # car → Car
        6: 1,  # bus → Bus
        8: 5,  # truck → Truck
        4: 3,  # motorcycle → Motorcycle
        # Pickups will be detected as cars (ID 2) in this mapping
    }

    # === Loop em todas as imagens do conjunto de teste ===
    for img_id in tqdm(coco_gt.getImgIds(), desc="Evaluating"):
        img_info = coco_gt.loadImgs(img_id)[0]
        file_name = img_info["file_name"]

        img_path = os.path.join(img_dir, file_name)
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        preds = detector.detect(Image.fromarray(
            img), score_threshold=cfg.detection_threshold)

        for box in preds:
            x1, y1, x2, y2, score, label = box
            w, h = x2 - x1, y2 - y1

            category_id = detector_id_to_category.get(int(label), None)
            if category_id is None:
                continue

            results.append({
                "image_id": img_id,
                "category_id": category_id,
                "bbox": [float(x1), float(y1), float(w), float(h)],
                "score": float(score)
            })

    res_file = "detections_results.json"
    print(len(results))
    with open(res_file, "w") as f:
        json.dump(results, f)

    coco_dt = coco_gt.loadRes(res_file)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()


if __name__ == "__main__":
    evaluate()
