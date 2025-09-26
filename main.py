import cv2
import numpy as np
import os
import sys
from collections import deque


class FootballDetector:
    def __init__(self):
        """
        Initialize the football detector with multiple detection methods.
        """
        # Pentru color-based detection
        # HSV range pentru alb (mingea de fotbal)
        self.lower_white = np.array([0, 0, 200])
        self.upper_white = np.array([180, 30, 255])

        # Pentru circle detection
        self.min_radius = 10
        self.max_radius = 100

        # Pentru tracking smoothing
        self.position_history = deque(maxlen=10)

        # Contouring parameters
        self.min_area = 100
        self.max_area = 10000

    def detect_by_color(self, frame):
        """
        Detectează minge pe baza culorii albe.
        """
        # Convert to HSV pentru better color detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Create mask pentru culoarea albă
        mask = cv2.inRange(hsv, self.lower_white, self.upper_white)

        # Noise reduction
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_candidate = None
        best_score = 0

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area or area > self.max_area:
                continue

            # Check circularity (mingea e rotundă)
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue

            circularity = 4 * np.pi * area / (perimeter * perimeter)

            # Score bazat pe area și circularitate
            score = area * circularity

            if circularity > 0.3 and score > best_score:  # Threshold pentru circularitate
                best_score = score
                best_candidate = contour

        return best_candidate, mask

    def detect_by_circles(self, frame):
        """
        Detectează minge folosind Hough Circle Transform.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (9, 9), 2)

        # Detect circles
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=50,
            param1=50,
            param2=30,
            minRadius=self.min_radius,
            maxRadius=self.max_radius
        )

        return circles

    def smooth_position(self, position):
        """
        Smoothing pentru poziția detectată folosind istoric.
        """
        if position is not None:
            self.position_history.append(position)

        if len(self.position_history) > 0:
            # Moving average
            positions = np.array(self.position_history)
            smoothed = np.mean(positions, axis=0)
            return tuple(map(int, smoothed))

        return None

    def detect_football(self, frame):
        """
        Main detection method - combină mai multe tehnici.
        """
        results = {}

        # Method 1: Color-based detection
        contour, mask = self.detect_by_color(frame)
        if contour is not None:
            # Get bounding circle
            (x, y), radius = cv2.minEnclosingCircle(contour)
            center = (int(x), int(y))
            radius = int(radius)
            results['color'] = {'center': center, 'radius': radius, 'contour': contour}

        # Method 2: Circle detection
        circles = self.detect_by_circles(frame)
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            if len(circles) > 0:
                # Take the most prominent circle
                best_circle = circles[0]  # Sorted by accumulator value
                center = (best_circle[0], best_circle[1])
                radius = best_circle[2]
                results['circle'] = {'center': center, 'radius': radius}

        # Choose best detection (prioritize color detection)
        if 'color' in results:
            detection = results['color']
        elif 'circle' in results:
            detection = results['circle']
        else:
            detection = None

        return detection, results, mask if contour is not None else None


def process_video(input_path, output_path, show_debug=False):
    """
    Process video și detectează mingea frame by frame.
    """
    # Initialize detector
    detector = FootballDetector()

    # Open video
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
        detection, all_results, mask = detector.detect_football(frame)

        # Draw detection results
        output_frame = frame.copy()

        if detection is not None:
            center = detection['center']
            radius = detection['radius']

            # Smooth the position
            smoothed_center = detector.smooth_position(center)
            if smoothed_center:
                center = smoothed_center

            # Draw detection
            cv2.circle(output_frame, center, radius, (0, 255, 0), 2)
            cv2.circle(output_frame, center, 3, (0, 0, 255), -1)

            # Add text
            cv2.putText(output_frame, f"Football detected",
                        (center[0] - 50, center[1] - radius - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Store detection data
            detections.append({
                'frame': frame_count,
                'center': center,
                'radius': radius,
                'timestamp': frame_count / fps
            })

        # Add frame counter
        cv2.putText(output_frame, f"Frame: {frame_count}/{total_frames}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Show debug info
        if show_debug and detection is not None:
            # Show all detection methods
            debug_frame = frame.copy()

            # Color detection
            if 'color' in all_results:
                color_det = all_results['color']
                cv2.circle(debug_frame, color_det['center'], color_det['radius'], (255, 0, 0), 2)
                cv2.putText(debug_frame, "Color", color_det['center'],
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            # Circle detection
            if 'circle' in all_results:
                circle_det = all_results['circle']
                cv2.circle(debug_frame, circle_det['center'], circle_det['radius'], (0, 0, 255), 2)
                cv2.putText(debug_frame, "Circle", circle_det['center'],
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            cv2.imshow('Debug - All Methods', debug_frame)

            if mask is not None:
                cv2.imshow('Color Mask', mask)

        # Write frame
        out.write(output_frame)

        # Show progress
        if frame_count % 30 == 0:  # Every second at 30fps
            progress = (frame_count / total_frames) * 100
            print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames})")

        # Optional: show real-time
        if show_debug:
            cv2.imshow('Football Detection', output_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    # Cleanup
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # Print statistics
    detection_rate = len(detections) / total_frames * 100
    print(f"\nDetection completed!")
    print(f"Total detections: {len(detections)}/{total_frames} ({detection_rate:.1f}%)")
    print(f"Output saved to: {output_path}")

    return detections


def main():
    """
    Main function - configurată pentru PyCharm
    """
    # Pentru testare rapidă în PyCharm - editează paths aici
    input_video = "test_videos/your_video.avi"  # Schimbă cu numele video-ului tău
    output_video = "output/detected_football.avi"

    # Asigură-te că folderele există
    os.makedirs("output", exist_ok=True)
    os.makedirs("test_videos", exist_ok=True)

    print("🏈 Football Detection System")
    print("=" * 50)

    # Check dacă avem argument din command line
    if len(sys.argv) > 1:
        input_video = sys.argv[1]
        if len(sys.argv) > 2:
            output_video = sys.argv[2]

    print(f"Input video: {input_video}")
    print(f"Output video: {output_video}")
    print(f"Show debug: True (pentru PyCharm)")
    print()

    # Check dacă video-ul există
    if not os.path.exists(input_video):
        print(f" Video file not found: {input_video}")
        print("\n Instructions:")
        print("1. Put your .avi video file in 'test_videos/' folder")
        print("2. Update the filename in main() function")
        print("3. Or run: python main.py path/to/your/video.avi")
        return

    try:
        print("🚀 Starting detection...")
        detections = process_video(input_video, output_video, show_debug=True)

        # Save detection data to CSV
        if detections:
            import pandas as pd
            df = pd.DataFrame(detections)
            csv_path = output_video.replace('.avi', '_detections.csv')
            df.to_csv(csv_path, index=False)
            print(f" Detection data saved to: {csv_path}")

        print(" Detection completed successfully!")

    except Exception as e:
        print(f" Error: {e}")
        print("\n Troubleshooting:")
        print("1. Make sure video file exists")
        print("2. Check video format (AVI, MP4, etc.)")
        print("3. Install required packages: pip install -r requirements.txt")


if __name__ == "__main__":
    main()