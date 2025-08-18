import cv2
import numpy as np
from sklearn.cluster import KMeans

def classify_color_hsv(color, colors):
    h, s, v = color
    
    best_match = None
    best_score = 0
    
    for color_name in colors:
        lower = np.array(colors[color_name]["lower"])
        upper = np.array(colors[color_name]["upper"])
        
        h_score = 1 - min(abs(h - lower[0]), abs(h - upper[0])) / (upper[0] - lower[0]) if upper[0] > lower[0] else 1
        s_score = 1 - min(abs(s - lower[1]), abs(s - upper[1])) / (upper[1] - lower[1]) if upper[1] > lower[1] else 1
        v_score = 1 - min(abs(v - lower[2]), abs(v - upper[2])) / (upper[2] - lower[2]) if upper[2] > lower[2] else 1
        
        total_score = (h_score + s_score + v_score) / 3
        
        if total_score > best_score:
            best_score = total_score
            best_match = color_name
    
    if best_score < 0.5:
        return "unknown", best_score
    return best_match, best_score

def get_color_kmeans_voting(roi, colors, k=3):
    pixels = roi.reshape(-1, 3)

    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(pixels)
    centers = kmeans.cluster_centers_.astype(int)

    votes = {}
    for idx, center in enumerate(centers):
        cluster_color = classify_color_hsv( cv2.cvtColor(np.uint8([[center]]), cv2.COLOR_RGB2HSV)[0,0], colors)
        cluster_size = np.sum(labels == idx)
        votes[cluster_color] = votes.get(cluster_color, 0) + cluster_size

    dominant_color = max(votes, key=votes.get)

    return dominant_color

def get_color_mean(rgb_color, colors):
    r, g, b = cv2.split(rgb_color)
    r = np.mean(r)
    g = np.mean(g)
    b = np.mean(b)

    return classify_color_hsv(cv2.cvtColor(np.uint8([[[r, g, b]]]), cv2.COLOR_RGB2HSV)[0,0], colors)

def get_color_histogram(roi, colors):
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)

    hist, _ = np.histogram(h, bins=180, range=[0, 180])
    dominant_hue = np.argmax(hist)

    mean_s = int(np.mean(s))
    mean_v = int(np.mean(v))

    representative_hsv = np.array([dominant_hue, mean_s, mean_v], dtype=int)
    color_name = classify_color_hsv(representative_hsv, colors)

    return color_name

def pick_color_detector(estimator):
    if estimator == 'histogram':
        return get_color_histogram
    
    if estimator == 'kmeans':
        return get_color_kmeans_voting
    
    if estimator == 'mean':
        return get_color_mean
    
    print(f"Erro: metodo {estimator} invalido. Usando histogram de fallback")
    return get_color_histogram

