import numpy as np
import torch
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_320_fpn,
    fasterrcnn_resnet50_fpn,
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    FasterRCNN_ResNet50_FPN_Weights
)

class FasterRCNNDetector:
    def __init__(self, backbone="mobilenet", weights="DEFAULT"):
        self.backbone = backbone.lower()
        
        if self.backbone == "mobilenet":
            weights_enum = getattr(FasterRCNN_MobileNet_V3_Large_320_FPN_Weights, weights, None)
            self.model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights_enum)
            self.transforms = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT.transforms()
        elif self.backbone == "resnet50":
            weights_enum = getattr(FasterRCNN_ResNet50_FPN_Weights, weights, None)
            self.model = fasterrcnn_resnet50_fpn(weights=weights_enum)
            self.transforms = FasterRCNN_ResNet50_FPN_Weights.DEFAULT.transforms()
        else:
            raise ValueError(f"Backbone {backbone} nao suportado. Escolha 'mobilenet' ou 'resnet50'")
        
        self.model.eval()

    def detect(self, frame, score_threshold=0.5):
        img_tensor = self.transforms(frame).unsqueeze(0)
        with torch.no_grad():
            preds = self.model(img_tensor)
        boxes, scores = preds[0]["boxes"], preds[0]["scores"]
        return np.array([
            [*boxes[i].cpu().numpy(), scores[i].item()]
            for i in range(len(scores)) if scores[i] > score_threshold
        ])