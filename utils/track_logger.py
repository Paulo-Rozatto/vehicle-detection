import csv
import os
from collections import defaultdict

class TrackLogger:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tracks = defaultdict(dict)
        os.makedirs(os.path.dirname(cfg.output.path), exist_ok=True)
        
    def update(self, track_id, frame_num, color, confidence):
        if 'start_frame' not in self.tracks[track_id]:
            self.tracks[track_id]['start_frame'] = frame_num
            self.tracks[track_id]['confidence'] = 0

        self.tracks[track_id]['color'] = color
        self.tracks[track_id]['end_frame'] = frame_num
        self.tracks[track_id]['confidence'] += confidence
        
    def save_to_csv(self):
        with open(self.cfg.output.path, 'w', newline='') as csvfile:
            fieldnames = ['video_id', 'track_id', 'frame_inicial', 'frame_final', 'cor', 'confianca_media']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            
            for track_id, data in self.tracks.items():
                writer.writerow({
                    'video_id': self.cfg.video_id,
                    'track_id': track_id,
                    'frame_inicial': data['start_frame'],
                    'frame_final': data['end_frame'],
                    'cor': data['color'],
                    'confianca_media': data['confidence'] / max(1, (data['end_frame'] - data['start_frame']))
                })