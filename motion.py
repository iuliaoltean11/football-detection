import cv2
import numpy as np
import os
import sys
from collections import deque


class FootballDetector:
    def __init__(self):
        """
        Initialize the football detector focusing on shape and movement.
        """
        # Circle detection parameters - adjusted for real ball
        self.min_radius = 15
        self.max_radius = 80

        # Motion detection
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=True)

        # Tracking history
        self.position_history = deque(maxlen=20)
        self.velocity_history = deque(maxlen=10)

        # Contour filtering
        self.min_area = 300
        self.max_area = 8000

        # Previous frame for motion analysis
        self.prev_gray = None

    def detect_by_circles(self, frame):
        """
        Enhanced circle detection with multiple parameter sets
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Apply adaptive histogram equalization pentru better contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # Multiple Gaussian blur levels
        blurred = cv2.GaussianBlur(enhanced, (9, 9), 2)

        # Try multiple parameter combinations
        param_sets = [
            {'param1': 50, 'param2': 30},
            {'param1': 100, 'param2': 20},
            {'param1': 80, 'param2': 25},
        ]

        all_circles = []

        for params in param_sets:
            circles = cv2.HoughCircles(
                blurred,
                cv2.HOUGH_GRADIENT,
                dp=1,
                minDist=60,  # Minimum distance between circles
                param1=params['param1'],
                param2=params['param2'],
                minRadius=self.min_radius,
                maxRadius=self.max_radius
            )

            if circles is not None:
                circles = np.round(circles[0, :]).astype("int")
                all_circles.extend(circles)

        return all_circles

    def detect_by_motion(self, frame):
        """
        Detect moving objects that could be the ball
        """
        # Apply background subtraction
        fg_mask = self.background_subtractor.apply(frame)

        # Clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

        # Find contours of moving objects
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area or area > self.max_area:
                continue

            # Get bounding circle
            (x, y), radius = cv2.minEnclosingCircle(contour)

            # Check aspect ratio (should be roughly circular)
            rect = cv2.boundingRect(contour)
            aspect_ratio = float(rect[2]) / rect[3] if rect[3] > 0 else 0

            # Filter based on shape properties
            if 0.6 <= aspect_ratio <= 1.4 and 15 <= radius <= 80:
                candidates.append({
                    'center': (int(x), int(y)),
                    'radius': int(radius),
                    'area': area,
                    'contour': contour
                })

        return candidates, fg_mask

    def detect_by_edge_circles(self, frame):
        """
        Circle detection based on edge detection
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Edge detection
        edges = cv2.Canny(gray, 50, 150)

        # Dilate edges pentru better circle detection
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=1)

        # Detect circles on edges
        circles = cv2.HoughCircles(
            edges,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=50,
            param1=50,
            param2=20,
            minRadius=self.min_radius,
            maxRadius=self.max_radius
        )

        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            return circles, edges

        return [], edges

    def calculate_velocity(self, current_pos):
        """
        Calculate velocity based on position history
        """
        if len(self.position_history) < 2:
            return None

        prev_pos = self.position_history[-1]
        velocity = (current_pos[0] - prev_pos[0], current_pos[1] - prev_pos[1])

        # Store velocity
        self.velocity_history.append(velocity)

        return velocity

    def predict_next_position(self, current_pos):
        """
        Predict where the ball might be in the next frame
        """
        if len(self.velocity_history) < 3:
            return current_pos

        # Average recent velocities
        recent_velocities = list(self.velocity_history)[-3:]
        avg_velocity = np.mean(recent_velocities, axis=0)

        # Predict next position
        predicted = (
            int(current_pos[0] + avg_velocity[0]),
            int(current_pos[1] + avg_velocity[1])
        )

        return predicted

    def score_candidate(self, candidate, frame_shape):
        """
        Score a detection candidate based on multiple factors
        """
        center = candidate['center']
        radius = candidate['radius']

        score = 0

        # Size score (prefer medium-sized objects)
        ideal_radius = 35
        size_score = max(0, 100 - abs(radius - ideal_radius) * 2)
        score += size_score * 0.3

        # Position score (avoid edges)
        height, width = frame_shape[:2]
        edge_distance = min(center[0], center[1], width - center[0], height - center[1])
        position_score = min(100, edge_distance * 2)
        score += position_score * 0.2

        # Movement prediction score
        if len(self.position_history) > 0:
            last_pos = self.position_history[-1]
            distance_moved = np.sqrt((center[0] - last_pos[0]) ** 2 + (center[1] - last_pos[1]) ** 2)

            # Reasonable movement (not too fast, not too slow)
            if 5 <= distance_moved <= 50:
                score += 50 * 0.3

        # Circularity bonus (if we have contour info)
        if 'contour' in candidate:
            contour = candidate['contour']
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                score += circularity * 100 * 0.2

        return score

    def detect_football(self, frame):
        """
        Main detection method combining multiple approaches
        """
        all_candidates = []
        debug_info = {}

        # Method 1: Circle detection
        circles = self.detect_by_circles(frame)
        for circle in circles:
            all_candidates.append({
                'center': (circle[0], circle[1]),
                'radius': circle[2],
                'method': 'circle',
                'confidence': 0.7
            })
        debug_info['circles'] = len(circles)

        # Method 2: Motion detection
        motion_candidates, fg_mask = self.detect_by_motion(frame)
        for candidate in motion_candidates:
            candidate['method'] = 'motion'
            candidate['confidence'] = 0.8
            all_candidates.append(candidate)
        debug_info['motion'] = len(motion_candidates)
        debug_info['fg_mask'] = fg_mask

        # Method 3: Edge-based circles
        edge_circles, edges = self.detect_by_edge_circles(frame)
        for circle in edge_circles:
            all_candidates.append({
                'center': (circle[0], circle[1]),
                'radius': circle[2],
                'method': 'edge',
                'confidence': 0.6
            })
        debug_info['edge_circles'] = len(edge_circles)
        debug_info['edges'] = edges

        # Score all candidates
        if all_candidates:
            for candidate in all_candidates:
                candidate['score'] = self.score_candidate(candidate, frame.shape)

            # Sort by score
            all_candidates.sort(key=lambda x: x['score'], reverse=True)

            # Return best candidate
            best = all_candidates[0]
            self.position_history.append(best['center'])

            return best, debug_info

        return None, debug_info


def process_video(input_path, output_path, show_debug=False):
    """
    Process video with enhanced ball detection
    """
    detector = FootballDetector()

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {input_path}")

    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video info: {width}x{height}, {fps} FPS, {total_frames} frames")

    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    detections = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Detect football
        detection, debug_info = detector.detect_football(frame)

        output_frame = frame.copy()

        # Draw detection
        if detection is not None:
            center = detection['center']
            radius = detection['radius']
            method = detection.get('method', 'unknown')
            score = detection.get('score', 0)

            # Draw main detection
            cv2.circle(output_frame, center, radius, (0, 255, 0), 3)
            cv2.circle(output_frame, center, 3, (0, 0, 255), -1)

            # Draw prediction if available
            predicted_pos = detector.predict_next_position(center)
            if predicted_pos != center:
                cv2.circle(output_frame, predicted_pos, 8, (255, 0, 255), 2)
                cv2.line(output_frame, center, predicted_pos, (255, 0, 255), 2)

            # Add info text
            cv2.putText(output_frame, f"Ball ({method}) - Score: {score:.0f}",
                        (center[0] - 60, center[1] - radius - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Calculate velocity
            velocity = detector.calculate_velocity(center)
            if velocity:
                speed = np.sqrt(velocity[0] ** 2 + velocity[1] ** 2)
                cv2.putText(output_frame, f"Speed: {speed:.1f}px/frame",
                            (center[0] - 60, center[1] + radius + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            # Store detection
            detections.append({
                'frame': frame_count,
                'center': center,
                'radius': radius,
                'method': method,
                'score': score,
                'timestamp': frame_count / fps,
                'velocity': velocity if velocity else (0, 0)
            })

        # Draw trajectory from history
        if len(detector.position_history) > 1:
            points = list(detector.position_history)
            for i in range(1, len(points)):
                cv2.line(output_frame, points[i - 1], points[i], (255, 255, 0), 2)

        # Frame info
        cv2.putText(output_frame, f"Frame: {frame_count}/{total_frames}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Debug info
        if detection:
            cv2.putText(output_frame,
                        f"Methods: C:{debug_info.get('circles', 0)} M:{debug_info.get('motion', 0)} E:{debug_info.get('edge_circles', 0)}",
                        (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Show debug windows
        if show_debug:
            if 'fg_mask' in debug_info:
                cv2.imshow('Motion Mask', debug_info['fg_mask'])
            if 'edges' in debug_info:
                cv2.imshow('Edges', debug_info['edges'])

            cv2.imshow('Ball Detection', output_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

        # Write frame
        out.write(output_frame)

        # Progress
        if frame_count % 30 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"Progress: {progress:.1f}% - Detections so far: {len(detections)}")

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # Statistics
    detection_rate = len(detections) / total_frames * 100
    print(f"\n🎯 Detection Results:")
    print(f"Total detections: {len(detections)}/{total_frames} ({detection_rate:.1f}%)")
    print(f"Output saved to: {output_path}")

    return detections


def main():
    """
    Main function with enhanced ball detection
    """
    input_video = "test_videos/rgb.avi"  # Your video file
    output_video = "output/detected_ball_enhanced.avi"

    os.makedirs("output", exist_ok=True)
    os.makedirs("test_videos", exist_ok=True)

    print("⚽ Enhanced Ball Detection System")
    print("🎯 Using: Shape + Motion + Edge detection")
    print("=" * 50)

    if len(sys.argv) > 1:
        input_video = sys.argv[1]
        if len(sys.argv) > 2:
            output_video = sys.argv[2]

    if not os.path.exists(input_video):
        print(f"❌ Video file not found: {input_video}")
        print("Put your video file in test_videos/ folder")
        return

    try:
        print("🚀 Starting enhanced detection...")
        detections = process_video(input_video, output_video, show_debug=True)

        # Save detailed CSV
        if detections:
            import pandas as pd
            df = pd.DataFrame(detections)
            csv_path = output_video.replace('.avi', '_detections.csv')
            df.to_csv(csv_path, index=False)
            print(f"📊 Detection data saved to: {csv_path}")

        print("✅ Enhanced detection completed!")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()