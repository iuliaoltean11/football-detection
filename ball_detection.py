from collections import deque
import pandas as pd
import cv2
import numpy as np
import os
import sys


class BallTracker:
    def __init__(self):
        self.recent_detections = deque(maxlen=10)
        self.last_known_position = None
        self.detection_confidence = 0
        # Urmărire graduală a mărimii
        self.size_history = deque(maxlen=5)  # Ultimele 5 mărimi
        self.expected_radius = 15  # Mărime inițială așteptată

    def add_detection(self, detection):
        if detection:
            self.recent_detections.append(detection)
            self.last_known_position = detection['center']
            self.detection_confidence = min(100, self.detection_confidence + 20)

            # Urmărește schimbarea graduală de mărime
            radius = detection.get('radius', 15)
            self.size_history.append(radius)
            if len(self.size_history) > 0:
                self.expected_radius = sum(self.size_history) / len(self.size_history)
        else:
            self.detection_confidence = max(0, self.detection_confidence - 10)

    def get_predicted_position(self):
        if len(self.recent_detections) >= 2:
            last = self.recent_detections[-1]
            prev = self.recent_detections[-2]

            dx = last['center'][0] - prev['center'][0]
            dy = last['center'][1] - prev['center'][1]

            pred_x = last['center'][0] + dx
            pred_y = last['center'][1] + dy

            return (int(pred_x), int(pred_y))

        return self.last_known_position

    def get_adaptive_size_range(self):
        """Returnează range de mărimi bazat pe istoricul recent - mai permisiv pentru minge foarte aproape"""
        # Folosește mărimea așteptată cu o marjă mai mare
        min_radius = max(3, int(self.expected_radius * 0.6))  # -40% (mai permisiv)
        max_radius = min(80, int(self.expected_radius * 2.0))  # +100% (mult mai mare pentru aproape)

        min_area = max(20, int(np.pi * min_radius * min_radius * 0.3))  # Mai permisiv
        max_area = min(8000, int(np.pi * max_radius * max_radius * 1.5))  # Mult mai mare

        return min_radius, max_radius, min_area, max_area


def detect_red_ball_with_tracking(frame, tracker):
    """
    Detectare cu tracking temporal - versiunea care funcționa bine + adaptive sizing
    """
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Range pentru roșu - parametrii care funcționau
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(mask1, mask2)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        tracker.add_detection(None)
        return None, red_mask

    # Obține range-urile adaptive
    min_radius, max_radius, min_area, max_area = tracker.get_adaptive_size_range()

    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)

        # Folosește range-urile adaptive în loc de fixe
        if area < min_area or area > max_area:
            continue

        (x, y), radius = cv2.minEnclosingCircle(contour)

        # Range adaptiv pentru raze
        if radius < min_radius or radius > max_radius:
            continue

        # Pozitie: mai permisiv pentru minge foarte aproape care poate apărea mai sus
        if y < height * 0.15:  # Redus de la 0.25 - mai permisiv
            continue

        # Edge margin mai mic pentru minge foarte aproape
        edge_margin = 20  # Redus de la 30
        if (x < edge_margin or x > width - edge_margin or
                y < edge_margin or y > height - edge_margin):
            continue

        rect = cv2.boundingRect(contour)
        aspect_ratio = rect[2] / rect[3] if rect[3] > 0 else 0

        # Aspect ratio mai permisiv pentru minge foarte aproape (poate fi puțin distorsionată)
        if aspect_ratio < 0.6 or aspect_ratio > 1.4:  # Mai permisiv de la 0.7-1.3
            continue

        circle_area = np.pi * radius * radius
        fullness = area / circle_area if circle_area > 0 else 0

        # Fullness mai permisiv pentru minge foarte mare
        min_fullness = 0.4 if radius > 25 else 0.5  # Mai permisiv pentru minge mare
        if fullness < min_fullness:
            continue

        roi_mask = np.zeros(red_mask.shape, dtype=np.uint8)
        cv2.circle(roi_mask, (int(x), int(y)), int(radius), 255, -1)
        overlap = cv2.bitwise_and(red_mask, roi_mask)
        red_intensity = np.sum(overlap > 0) / np.sum(roi_mask > 0)

        # Red intensity mai permisiv pentru minge mare (lighting poate fi diferit)
        min_red_intensity = 0.5 if radius > 25 else 0.6  # Mai permisiv pentru minge mare
        if red_intensity < min_red_intensity:
            continue

        base_score = area * fullness * red_intensity

        # Bonus pentru continuitate
        continuity_bonus = 0
        if tracker.last_known_position:
            distance = np.sqrt((x - tracker.last_known_position[0]) ** 2 +
                               (y - tracker.last_known_position[1]) ** 2)
            if distance < 40:
                continuity_bonus = 100 - distance * 2

        # Bonus pentru mărime consistentă cu așteptarea
        size_bonus = 0
        if abs(radius - tracker.expected_radius) < tracker.expected_radius * 0.4:
            size_bonus = 30

        total_score = base_score + continuity_bonus + size_bonus

        candidates.append({
            'center': (int(x), int(y)),
            'radius': int(radius),
            'area': area,
            'fullness': fullness,
            'red_intensity': red_intensity,
            'score': total_score,
            'y_position': y
        })

    if not candidates:
        if tracker.detection_confidence > 30:
            predicted_pos = tracker.get_predicted_position()
            if predicted_pos:
                pred_detection = {
                    'center': predicted_pos,
                    'radius': int(tracker.expected_radius),
                    'area': int(np.pi * tracker.expected_radius * tracker.expected_radius),
                    'fullness': 0.8,
                    'predicted': True
                }
                tracker.add_detection(pred_detection)
                return pred_detection, red_mask

        tracker.add_detection(None)
        return None, red_mask

    best_candidate = max(candidates, key=lambda c: c['score'])
    tracker.add_detection(best_candidate)
    return best_candidate, red_mask


def process_video_simple(input_path, output_path):
    """
    Procesare cu tracking temporal - versiunea care funcționa
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Nu pot deschide: {input_path}")
        return []

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {width}x{height}, {fps}fps, {total_frames} frames")

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    tracker = BallTracker()

    frame_count = 0
    detections = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        detection, red_mask = detect_red_ball_with_tracking(frame, tracker)

        output_frame = frame.copy()

        if detection:
            center = detection['center']
            radius = detection['radius']
            area = detection.get('area', 0)
            is_predicted = detection.get('predicted', False)

            color = (0, 150, 255) if is_predicted else (0, 255, 0)

            cv2.circle(output_frame, center, radius, color, 2)
            cv2.circle(output_frame, center, 2, (0, 0, 255), -1)

            # Afișează și mărimea așteptată pentru debug
            label = f"Ball {'(pred)' if is_predicted else ''} r:{radius} exp:{tracker.expected_radius:.1f}"
            cv2.putText(output_frame, label,
                        (center[0] - 60, center[1] - radius - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 2)

            detections.append({
                'frame': frame_count,
                'x': center[0],
                'y': center[1],
                'radius': radius,
                'area': area,
                'predicted': is_predicted,
                'confidence': tracker.detection_confidence,
                'expected_radius': tracker.expected_radius,
                'time': frame_count / fps
            })

        # Traiectoria
        if len(tracker.recent_detections) > 1:
            points = [det['center'] for det in tracker.recent_detections]
            for i in range(1, len(points)):
                cv2.line(output_frame, points[i - 1], points[i], (255, 255, 0), 2)

        cv2.putText(output_frame, f"Frame: {frame_count}/{total_frames}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        rate = len(detections) / frame_count * 100 if frame_count > 0 else 0
        cv2.putText(output_frame, f"Detections: {len(detections)} ({rate:.1f}%)",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.putText(output_frame, f"Confidence: {tracker.detection_confidence:.0f}%",
                    (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Expected size pentru debug
        cv2.putText(output_frame, f"Exp radius: {tracker.expected_radius:.1f}",
                    (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow('Simple Detection', output_frame)
        cv2.imshow('Red Mask', red_mask)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

        out.write(output_frame)

        if frame_count % 30 == 0:
            print(
                f"{frame_count / total_frames * 100:.1f}% - {len(detections)} detections - Confidence: {tracker.detection_confidence}% - Exp radius: {tracker.expected_radius:.1f}")

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"Rezultat final: {len(detections)}/{total_frames} ({len(detections) / total_frames * 100:.1f}%)")

    return detections


def main():
    input_video = "test_videos/rgb.avi"
    output_video = "output/adaptive_size_detection.avi"

    os.makedirs("output", exist_ok=True)

    if len(sys.argv) > 1:
        input_video = sys.argv[1]

    if not os.path.exists(input_video):
        print(f"Video inexistent: {input_video}")
        return

    print("Detectare cu adaptive sizing")
    print("=" * 40)

    try:
        detections = process_video_simple(input_video, output_video)

        if detections:
            import pandas as pd
            df = pd.DataFrame(detections)
            csv_path = output_video.replace('.avi', '.csv')
            df.to_csv(csv_path, index=False)
            print(f"Date salvate: {csv_path}")

        print("Gata!")

    except Exception as e:
        print(f"Eroare: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()