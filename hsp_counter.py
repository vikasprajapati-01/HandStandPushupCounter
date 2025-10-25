import cv2
import mediapipe as mp
import numpy as np
import time
import argparse

class HandstandPushupCounter:
    def __init__(self, down_threshold=0.3, up_threshold=0.6):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.drawer = mp.solutions.drawing_utils
        self.styles = mp.solutions.drawing_styles

        self.count = 0
        self.state = "waiting_down"
        self.down_threshold = down_threshold
        self.up_threshold = up_threshold
        self.last_y_ratio = None
        self.last_handstand = False

    def detect_handstand(self, landmarks):
        nose = landmarks[self.mp_pose.PoseLandmark.NOSE.value]
        left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        left_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value]
        right_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP.value]
        left_ankle = landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value]
        right_ankle = landmarks[self.mp_pose.PoseLandmark.RIGHT_ANKLE.value]

        nose_below_hips = nose.y > left_hip.y and nose.y > right_hip.y
        ankles_above_hips = left_ankle.y < left_hip.y and right_ankle.y < right_hip.y
        shoulder_mid_x = (left_shoulder.x + right_shoulder.x) / 2
        hip_mid_x = (left_hip.x + right_hip.x) / 2
        aligned = abs(shoulder_mid_x - hip_mid_x) < 0.1

        return nose_below_hips and ankles_above_hips and aligned

    def calculate_y_ratio(self, landmarks):
        left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value]
        right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST.value]
        nose = landmarks[self.mp_pose.PoseLandmark.NOSE.value]

        shoulders_y = (left_shoulder.y + right_shoulder.y) / 2
        wrists_y = (left_wrist.y + right_wrist.y) / 2
        ratio = max(0, min(1, abs(nose.y - shoulders_y) / max(0.1, abs(shoulders_y - wrists_y))))
        return ratio

    def process_frame(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(frame_rgb)
        height, width, _ = frame.shape

        if results.pose_landmarks:
            self.drawer.draw_landmarks(
                frame,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.styles.get_default_pose_landmarks_style()
            )

            landmarks = results.pose_landmarks.landmark
            is_handstand = self.detect_handstand(landmarks)
            y_ratio = self.calculate_y_ratio(landmarks)

            if not is_handstand:
                self.state = "waiting_down"
                cv2.putText(frame, "Not a handstand", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                if self.state == "waiting_down":
                    if y_ratio < self.down_threshold:
                        self.state = "waiting_up"
                        cv2.putText(frame, "Down!", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    else:
                        cv2.putText(frame, "Go up!", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                elif self.state == "waiting_up":
                    if y_ratio > self.up_threshold:
                        self.count += 1
                        self.state = "waiting_down"
                        cv2.putText(frame, "Nice rep!", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    else:
                        cv2.putText(frame, "Come down", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.putText(frame, f"y_ratio: {y_ratio:.2f}", (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        else:
            cv2.putText(frame, "No body detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.putText(frame, f"Reps: {self.count}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
        cv2.putText(frame, "Press Q to exit", (10, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        return frame

def main():
    parser = argparse.ArgumentParser(description='Handstand Push-up Counter')
    parser.add_argument('--down_threshold', type=float, default=0.3,
                        help='y_ratio for bottom position')
    parser.add_argument('--up_threshold', type=float, default=0.6,
                        help='y_ratio for top position')
    parser.add_argument('--camera', type=int, default=0,
                        help='Camera index')
    parser.add_argument('--flip', action='store_true',
                        help='Flip camera horizontally')
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    # cap = cv2.VideoCapture("http://<ip_address/video")
    counter = HandstandPushupCounter(
        down_threshold=args.down_threshold,
        up_threshold=args.up_threshold
    )

    fps_start = time.time()
    fps_count = 0
    fps = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Can't read frame")
            break

        if args.flip:
            frame = cv2.flip(frame, 1)

        frame = counter.process_frame(frame)

        fps_count += 1
        if time.time() - fps_start >= 1.0:
            fps = fps_count
            fps_count = 0
            fps_start = time.time()

        cv2.putText(frame, f"FPS: {fps}", (frame.shape[1] - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow('Handstand Push-up Counter', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
