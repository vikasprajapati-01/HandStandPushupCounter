import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

class HandstandVisualizer:
    def __init__(self, history_length=50):
        self.history_length = history_length
        self.y_ratio_history = []
        self.rep_history = []
        self.rep_positions = []
        self.bar_height = 30
        self.bar_margin = 10
        self.fig, self.ax = plt.subplots(figsize=(5, 2))
        self.ax.set_ylim(0, 1)
        self.ax.set_xlim(0, self.history_length)
        self.ax.set_ylabel('Pushup Depth')
        self.ax.grid(True, alpha=0.3)
        self.line, = self.ax.plot([], [], 'b-')
        self.rep_markers = self.ax.plot([], [], 'ro', ms=8)[0]
        self.canvas = FigureCanvas(self.fig)

    def update_history(self, y_ratio, is_rep_completed=False):
        self.y_ratio_history.append(y_ratio)
        self.rep_history.append(is_rep_completed)
        if len(self.y_ratio_history) > self.history_length:
            self.y_ratio_history = self.y_ratio_history[-self.history_length:]
            self.rep_history = self.rep_history[-self.history_length:]
        self.rep_positions = [i for i, rep in enumerate(self.rep_history) if rep]

    def draw_progress_bar(self, frame, y_ratio, in_handstand):
        height, width, _ = frame.shape
        bar_width = width - 2 * self.bar_margin
        cv2.rectangle(frame, 
                     (self.bar_margin, height - self.bar_height - self.bar_margin),
                     (self.bar_margin + bar_width, height - self.bar_margin),
                     (50, 50, 50), -1)
        progress_width = int(bar_width * y_ratio)
        if not in_handstand:
            bar_color = (0, 0, 200)
        elif y_ratio < 0.4:
            bar_color = (0, 215, 255)
        else:
            bar_color = (0, 255, 0)
        cv2.rectangle(frame, 
                     (self.bar_margin, height - self.bar_height - self.bar_margin),
                     (self.bar_margin + progress_width, height - self.bar_margin),
                     bar_color, -1)
        cv2.putText(frame, "DOWN", 
                   (self.bar_margin + 10, height - self.bar_margin - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, "UP", 
                   (self.bar_margin + bar_width - 40, height - self.bar_margin - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return frame
    
    def draw_performance_graph(self, frame, y_ratio, is_rep_completed=False):
        self.update_history(y_ratio, is_rep_completed)
        x_data = list(range(len(self.y_ratio_history)))
        self.line.set_data(x_data, self.y_ratio_history)
        if self.rep_positions:
            self.rep_markers.set_data(
                [self.rep_positions], 
                [self.y_ratio_history[i] for i in self.rep_positions]
            )
        else:
            self.rep_markers.set_data([], [])
        self.ax.set_xlim(max(0, len(self.y_ratio_history) - self.history_length), 
                         max(self.history_length, len(self.y_ratio_history)))
        self.fig.canvas.draw()
        self.fig.canvas.draw()
        plot_img = np.array(self.fig.canvas.renderer.buffer_rgba())
        plot_img = cv2.cvtColor(plot_img, cv2.COLOR_RGBA2BGR)
        height, width, _ = frame.shape
        graph_h, graph_w, _ = plot_img.shape
        x_offset = width - graph_w - 10
        y_offset = 70
        overlay = frame.copy()
        cv2.rectangle(overlay, 
                     (x_offset - 10, y_offset - 10),
                     (x_offset + graph_w + 10, y_offset + graph_h + 10),
                     (0, 0, 0), -1)
        alpha = 0.7
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
        frame[y_offset:y_offset+graph_h, x_offset:x_offset+graph_w] = plot_img
        return frame

    def draw_form_feedback(self, frame, landmarks, mp_pose):
        height, width, _ = frame.shape
        feedback_text = []
        if landmarks:
            left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
            right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
            left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
            right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]
            left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
            right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
            shoulders_x_diff = abs(left_shoulder.x - right_shoulder.x) * width
            if shoulders_x_diff > width * 0.15:
                feedback_text.append("Align shoulders")
            wrists_x_diff = abs(left_wrist.x - right_wrist.x) * width
            if wrists_x_diff > width * 0.2:
                feedback_text.append("Align wrists")
            shoulders_midpoint_x = (left_shoulder.x + right_shoulder.x) / 2
            hips_midpoint_x = (left_hip.x + right_hip.x) / 2
            if abs(shoulders_midpoint_x - hips_midpoint_x) > 0.08:
                feedback_text.append("Straighten body")
        y_pos = height - 150
        for text in feedback_text:
            cv2.putText(frame, text, (10, y_pos), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            y_pos += 30
        return frame
