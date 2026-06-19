import argparse
from collections import Counter, deque
from datetime import datetime
import os
import pickle
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from asl_utils import CONTROL_LABELS, HandLandmarkExtractor, load_labels, normalize_landmarks


PALETTE = {
    "bg": "#f5f1ea",
    "surface": "#fffdfa",
    "surface_alt": "#efe6d9",
    "panel": "#f8f3ec",
    "ink": "#241f1a",
    "muted": "#75695d",
    "accent": "#8c6a43",
    "accent_soft": "#d6c2a7",
    "success": "#5f7a65",
    "warning": "#b78a52",
    "brand": "#6e5237",
    "border": "#ddd1c2",
    "shadow": "#ebe2d6",
    "video_bg": "#ede4d8",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Polished sign language translator")
    parser.add_argument("--model", default=default_model_path(), help="Path to trained model")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--threshold", type=float, default=0.85, help="Minimum confidence")
    parser.add_argument("--stable-frames", type=int, default=8, help="Frames required to commit")
    return parser.parse_args()


def apply_token(text: str, token: str) -> str:
    if token == "space":
        return text if text.endswith(" ") or not text else text + " "
    if token == "del":
        return text[:-1] if text else text
    if token == "nothing":
        return text
    return text + token


def open_camera(camera_index: int) -> cv2.VideoCapture:
    for index in [camera_index, 1, 0]:
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
    raise RuntimeError("Unable to open any camera. Check webcam permissions and availability.")


def default_model_path() -> str:
    if os.path.exists("model.pkl"):
        return "model.pkl"
    return "model.h5"


def load_prediction_model(model_path: str):
    if model_path.endswith(".pkl"):
        with open(model_path, "rb") as file:
            return pickle.load(file)

    from tensorflow.keras.models import load_model

    return load_model(model_path)


def predict_probabilities(model, features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=np.float32).reshape(1, 63)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[0]
    return model.predict(features, verbose=0)[0]


def predict_best_orientation(model, raw_keypoints: np.ndarray) -> np.ndarray:
    normal_keypoints = normalize_landmarks(raw_keypoints, mirror_x=False)
    mirrored_keypoints = normalize_landmarks(raw_keypoints, mirror_x=True)

    normal_predictions = predict_probabilities(model, normal_keypoints)
    mirrored_predictions = predict_probabilities(model, mirrored_keypoints)

    if float(np.max(mirrored_predictions)) > float(np.max(normal_predictions)):
        return mirrored_predictions
    return normal_predictions


class TranslatorApp:
    def __init__(self, root: tk.Tk, args) -> None:
        self.root = root
        self.args = args
        self.root.title("Sign Language Translator")
        self.root.geometry("1460x900")
        self.root.minsize(1280, 820)
        self.root.configure(bg=PALETTE["bg"])

        self.labels = load_labels()
        self.model = load_prediction_model(args.model)
        if hasattr(self.model, "classes_"):
            model_class_count = len(self.model.classes_)
        else:
            model_class_count = self.model.output_shape[-1]
        if model_class_count != len(self.labels):
            raise RuntimeError(
                f"Model predicts {model_class_count} classes but {len(self.labels)} labels were found."
            )

        self.extractor = HandLandmarkExtractor(
            static_image_mode=False,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.65,
            model_complexity=0,
        )
        self.cap = open_camera(args.camera)

        self.prediction_window = deque(maxlen=args.stable_frames)
        self.probability_window = deque(maxlen=max(5, args.stable_frames))
        self.translated_text = ""
        self.accepted_label = "Waiting..."
        self.confidence = 0.0
        self.active_token = None
        self.hold_frames = 0
        self.top_predictions = []
        self.running = True
        self.current_frame = None
        self.saved_status = tk.StringVar(value="Ready for live translation")
        self.characters_var = tk.StringVar(value="0")
        self.words_var = tk.StringVar(value="0")
        self.landmarks_var = tk.StringVar(value="0/21")
        self.frame_index = 0
        self.last_photo = None

        self._configure_style()
        self._build_ui()
        self._update_loop()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _configure_style(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")

        style.configure("App.TFrame", background=PALETTE["bg"])
        style.configure("Card.TFrame", background=PALETTE["surface"], relief="flat")
        style.configure("AccentCard.TFrame", background=PALETTE["surface_alt"], relief="flat")
        style.configure(
            "Title.TLabel",
            background=PALETTE["bg"],
            foreground=PALETTE["ink"],
            font=("Avenir Next", 30, "bold"),
        )
        style.configure(
            "Body.TLabel",
            background=PALETTE["bg"],
            foreground=PALETTE["muted"],
            font=("Avenir Next", 12),
        )
        style.configure(
            "CardTitle.TLabel",
            background=PALETTE["surface"],
            foreground=PALETTE["ink"],
            font=("Avenir Next", 17, "bold"),
        )
        style.configure(
            "Metric.TLabel",
            background=PALETTE["surface"],
            foreground=PALETTE["accent"],
            font=("Avenir Next", 24, "bold"),
        )
        style.configure(
            "CardBody.TLabel",
            background=PALETTE["surface"],
            foreground=PALETTE["muted"],
            font=("Avenir Next", 11),
        )
        style.configure(
            "Accent.TButton",
            background=PALETTE["accent"],
            foreground="#ffffff",
            font=("Avenir Next", 11, "bold"),
            borderwidth=0,
            focusthickness=0,
            padding=(18, 12),
        )
        style.map("Accent.TButton", background=[("active", "#745839")])
        style.configure(
            "Ghost.TButton",
            background=PALETTE["surface"],
            foreground=PALETTE["ink"],
            font=("Avenir Next", 11, "bold"),
            borderwidth=1,
            relief="solid",
            padding=(18, 12),
        )
        style.map("Ghost.TButton", background=[("active", "#f2ece4")])

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, style="App.TFrame", padding=24)
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer, style="App.TFrame")
        header.pack(fill="x")

        brand_row = tk.Frame(header, bg=PALETTE["bg"])
        brand_row.pack(fill="x")

        brand_mark = tk.Canvas(
            brand_row,
            width=74,
            height=74,
            bg=PALETTE["bg"],
            highlightthickness=0,
        )
        brand_mark.pack(side="left", pady=(0, 12))
        brand_mark.create_oval(5, 5, 69, 69, fill=PALETTE["surface"], outline=PALETTE["border"], width=2)
        brand_mark.create_line(25, 52, 25, 28, fill=PALETTE["brand"], width=4, capstyle=tk.ROUND)
        brand_mark.create_line(33, 52, 33, 22, fill=PALETTE["brand"], width=4, capstyle=tk.ROUND)
        brand_mark.create_line(41, 52, 41, 25, fill=PALETTE["brand"], width=4, capstyle=tk.ROUND)
        brand_mark.create_line(49, 52, 49, 31, fill=PALETTE["brand"], width=4, capstyle=tk.ROUND)
        brand_mark.create_arc(20, 40, 54, 66, start=200, extent=145, style=tk.ARC, outline=PALETTE["brand"], width=4)

        title_stack = tk.Frame(brand_row, bg=PALETTE["bg"])
        title_stack.pack(side="left", padx=(14, 0), pady=(0, 12))
        ttk.Label(title_stack, text="Sign Language Translator", style="Title.TLabel").pack(anchor="w")
        header_rule = tk.Frame(header, bg=PALETTE["border"], height=1)
        header_rule.pack(fill="x", pady=(0, 18))

        body = ttk.Frame(outer, style="App.TFrame")
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        left = ttk.Frame(body, style="App.TFrame")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        left.rowconfigure(0, weight=1)
        left.rowconfigure(1, weight=0)
        left.columnconfigure(0, weight=1)

        video_card = tk.Frame(left, bg=PALETTE["surface"], highlightthickness=1, highlightbackground=PALETTE["border"])
        video_card.grid(row=0, column=0, sticky="nsew")
        video_header = tk.Frame(video_card, bg=PALETTE["surface"])
        video_header.pack(fill="x", padx=20, pady=(20, 12))
        header_copy = tk.Frame(video_header, bg=PALETTE["surface"])
        header_copy.pack(side="left")
        tk.Label(
            header_copy,
            text="Live Camera Feed",
            bg=PALETTE["surface"],
            fg=PALETTE["ink"],
            font=("Avenir Next", 17, "bold"),
        ).pack(anchor="w")
        self.live_badge = tk.Label(
            video_header,
            text="LIVE",
            bg=PALETTE["brand"],
            fg="white",
            font=("Avenir Next", 10, "bold"),
            padx=12,
            pady=6,
        )
        self.live_badge.pack(side="right")

        self.video_label = tk.Label(
            video_card,
            bg=PALETTE["video_bg"],
            bd=0,
            width=800,
            height=520,
        )
        self.video_label.pack(fill="both", expand=True, padx=20, pady=(0, 20))

        controls = tk.Frame(left, bg=PALETTE["bg"])
        controls.grid(row=1, column=0, sticky="ew", pady=(16, 0))
        self.toggle_button = ttk.Button(
            controls,
            text="Pause Camera",
            style="Accent.TButton",
            command=self.toggle_camera,
        )
        self.toggle_button.pack(side="left")
        ttk.Button(controls, text="Clear Text", style="Ghost.TButton", command=self.clear_text).pack(side="left", padx=12)
        ttk.Button(controls, text="Export Transcript", style="Ghost.TButton", command=self.export_transcript).pack(side="left")
        tk.Label(
            controls,
            textvariable=self.saved_status,
            bg=PALETTE["bg"],
            fg=PALETTE["muted"],
            font=("Avenir Next", 10),
        ).pack(side="left", padx=(16, 0))
        ttk.Button(controls, text="Quit", style="Ghost.TButton", command=self.close).pack(side="left")

        right = ttk.Frame(body, style="App.TFrame")
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)

        status_card = tk.Frame(right, bg=PALETTE["surface_alt"], highlightthickness=1, highlightbackground=PALETTE["border"])
        status_card.pack(fill="x")
        tk.Label(
            status_card,
            text="Recognition Status",
            bg=PALETTE["surface_alt"],
            fg=PALETTE["ink"],
            font=("Avenir Next", 17, "bold"),
        ).pack(anchor="w", padx=18, pady=(18, 6))

        metrics = tk.Frame(status_card, bg=PALETTE["surface_alt"])
        metrics.pack(fill="x", padx=18, pady=(0, 18))
        metrics.columnconfigure(0, weight=1)
        metrics.columnconfigure(1, weight=1)

        self.detected_var = tk.StringVar(value="Waiting...")
        self.confidence_var = tk.StringVar(value="0.00")
        self.mode_var = tk.StringVar(value="Live")

        self._metric_block(metrics, "Detected Sign", self.detected_var, 0, 0)
        self._metric_block(metrics, "Confidence", self.confidence_var, 0, 1)
        self._metric_block(metrics, "Mode", self.mode_var, 1, 0)
        self._metric_block(metrics, "Landmarks", self.landmarks_var, 1, 1)

        transcript_card = tk.Frame(right, bg=PALETTE["panel"], highlightthickness=1, highlightbackground=PALETTE["border"])
        transcript_card.pack(fill="both", expand=False, pady=14)
        transcript_header = tk.Frame(transcript_card, bg=PALETTE["panel"])
        transcript_header.pack(fill="x", padx=18, pady=(18, 8))
        tk.Label(
            transcript_header,
            text="Translated Text",
            bg=PALETTE["panel"],
            fg=PALETTE["ink"],
            font=("Avenir Next", 17, "bold"),
        ).pack(side="left")
        stats = tk.Frame(transcript_header, bg=PALETTE["panel"])
        stats.pack(side="right")
        tk.Label(
            stats,
            text="Words",
            bg=PALETTE["panel"],
            fg=PALETTE["muted"],
            font=("Avenir Next", 10, "bold"),
        ).pack(side="left")
        tk.Label(
            stats,
            textvariable=self.words_var,
            bg=PALETTE["panel"],
            fg=PALETTE["warning"],
            font=("Avenir Next", 13, "bold"),
            padx=6,
        ).pack(side="left")
        tk.Label(
            stats,
            text="Characters",
            bg=PALETTE["panel"],
            fg=PALETTE["muted"],
            font=("Avenir Next", 10, "bold"),
        ).pack(side="left", padx=(10, 0))
        tk.Label(
            stats,
            textvariable=self.characters_var,
            bg=PALETTE["panel"],
            fg=PALETTE["warning"],
            font=("Avenir Next", 13, "bold"),
            padx=6,
        ).pack(side="left")

        self.transcript = tk.Text(
            transcript_card,
            height=7,
            wrap="word",
            bg=PALETTE["panel"],
            fg=PALETTE["ink"],
            bd=0,
            insertbackground=PALETTE["accent"],
            font=("Avenir Next", 18),
            padx=18,
            pady=8,
        )
        self.transcript.pack(fill="both", expand=True, padx=4, pady=(0, 16))
        self.transcript.insert("1.0", "Your translated text will appear here.")
        self.transcript.configure(state="disabled")

        insights_card = tk.Frame(right, bg=PALETTE["surface"], highlightthickness=1, highlightbackground=PALETTE["border"])
        insights_card.pack(fill="both", expand=True)
        tk.Label(
            insights_card,
            text="Prediction Insights",
            bg=PALETTE["surface"],
            fg=PALETTE["ink"],
            font=("Avenir Next", 17, "bold"),
        ).pack(anchor="w", padx=18, pady=(18, 8))

        self.prediction_rows = []
        for _ in range(3):
            row = tk.Frame(insights_card, bg=PALETTE["surface"])
            row.pack(fill="x", padx=18, pady=10)
            label = tk.Label(row, text="--", bg=PALETTE["surface"], fg=PALETTE["ink"], font=("Avenir Next", 13, "bold"))
            label.pack(anchor="w")
            bar_bg = tk.Frame(row, bg="#2e2e2e", height=10)
            bar_bg.pack(fill="x", pady=6)
            bar_fill = tk.Frame(bar_bg, bg=PALETTE["warning"], height=10, width=10)
            bar_fill.place(x=0, y=0, relheight=1.0)
            score = tk.Label(row, text="0%", bg=PALETTE["surface"], fg=PALETTE["muted"], font=("Avenir Next", 11))
            score.pack(anchor="e")
            self.prediction_rows.append((label, bar_bg, bar_fill, score))

    def _metric_block(self, parent, title: str, variable: tk.StringVar, row: int, column: int) -> None:
        block = tk.Frame(parent, bg=PALETTE["surface_alt"])
        block.grid(row=row, column=column, sticky="ew", padx=(0, 10), pady=(0, 10))
        tk.Label(
            block,
            text=title,
            bg=PALETTE["surface_alt"],
            fg=PALETTE["muted"],
            font=("Avenir Next", 10, "bold"),
        ).pack(anchor="w")
        tk.Label(
            block,
            textvariable=variable,
            bg=PALETTE["surface_alt"],
            fg=PALETTE["accent"],
            font=("Avenir Next", 22, "bold"),
        ).pack(anchor="w", pady=(2, 0))

    def toggle_camera(self) -> None:
        self.running = not self.running
        self.mode_var.set("Live" if self.running else "Paused")
        self.toggle_button.configure(text="Pause Camera" if self.running else "Resume Camera")
        self.live_badge.configure(
            text="LIVE" if self.running else "PAUSED",
            bg=PALETTE["brand"] if self.running else PALETTE["muted"],
        )

    def clear_text(self) -> None:
        self.translated_text = ""
        self.active_token = None
        self.hold_frames = 0
        self.prediction_window.clear()
        self.probability_window.clear()
        self.saved_status.set("Transcript cleared")
        self._refresh_transcript()

    def _refresh_transcript(self) -> None:
        clean_text = self.translated_text.strip()
        display_text = clean_text or "Your translated text will appear here."
        self.transcript.configure(state="normal")
        self.transcript.delete("1.0", "end")
        self.transcript.insert("1.0", display_text)
        self.transcript.configure(state="disabled")
        self.words_var.set(str(len([word for word in clean_text.split() if word])))
        self.characters_var.set(str(len(clean_text)))

    def export_transcript(self) -> None:
        transcript = self.translated_text.strip()
        if not transcript:
            self.saved_status.set("Nothing to export yet")
            return

        default_name = f"sign_translation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        file_path = filedialog.asksaveasfilename(
            title="Export Transcript",
            initialfile=default_name,
            defaultextension=".txt",
            filetypes=[("Text Files", "*.txt")],
        )
        if not file_path:
            self.saved_status.set("Export cancelled")
            return

        export_content = (
            "Sign Language Translator Export\n"
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            f"{transcript}\n"
        )
        Path(file_path).write_text(export_content, encoding="utf-8")
        self.saved_status.set(f"Saved to {Path(file_path).name}")

    def _update_predictions_panel(self) -> None:
        for index, row in enumerate(self.prediction_rows):
            label_widget, bar_bg, bar_fill, score_widget = row
            if index < len(self.top_predictions):
                label, score = self.top_predictions[index]
                label_widget.config(text=label.upper())
                score_widget.config(text=f"{score * 100:.1f}%")
                bar_bg.update_idletasks()
                width = max(18, int(bar_bg.winfo_width() * score))
                bar_fill.config(width=width)
            else:
                label_widget.config(text="--")
                score_widget.config(text="0%")
                bar_fill.config(width=12)

    def _process_frame(self, frame, run_prediction: bool = True):
        result = self.extractor.detect(frame)
        landmark_count = self.extractor.annotate(frame, result=result)
        hand_visible = landmark_count > 0
        self.landmarks_var.set(f"{landmark_count}/21")
        if run_prediction:
            self.top_predictions = []

        if hand_visible and run_prediction:
            hand = result.multi_hand_landmarks[0]
            raw_keypoints = np.array(
                [[landmark.x, landmark.y, landmark.z] for landmark in hand.landmark],
                dtype=np.float32,
            ).flatten()
            predictions = predict_best_orientation(self.model, raw_keypoints)
            self.probability_window.append(predictions)
            averaged_predictions = np.mean(np.stack(self.probability_window), axis=0)
            best_index = int(np.argmax(averaged_predictions))
            self.prediction_window.append(best_index)
            self.confidence = float(averaged_predictions[best_index])
            top_indices = np.argsort(averaged_predictions)[-3:][::-1]
            self.top_predictions = [(self.labels[index], float(averaged_predictions[index])) for index in top_indices]

            most_common_index, votes = Counter(self.prediction_window).most_common(1)[0]
            candidate = self.labels[most_common_index]
            stable_ratio = votes / len(self.prediction_window)

            if self.confidence >= max(0.72, self.args.threshold - 0.08) and stable_ratio >= 0.75:
                self.accepted_label = candidate
                if self.accepted_label == self.active_token:
                    self.hold_frames += 1
                else:
                    self.active_token = self.accepted_label
                    self.hold_frames = 1

                if self.hold_frames == self.args.stable_frames:
                    self.translated_text = apply_token(self.translated_text, self.accepted_label)
                    self._refresh_transcript()
            else:
                self.accepted_label = "Uncertain"
                self.active_token = None
                self.hold_frames = 0
        elif not hand_visible:
            self.prediction_window.clear()
            self.probability_window.clear()
            self.accepted_label = "No hand"
            self.confidence = 0.0
            self.active_token = None
            self.hold_frames = 0

    def _update_loop(self) -> None:
        if self.running:
            ok, frame = self.cap.read()
            if ok:
                self.frame_index += 1
                self._process_frame(frame, run_prediction=True)
                display_frame = cv2.flip(frame, 1)
                display_frame = cv2.resize(display_frame, (800, 520), interpolation=cv2.INTER_LINEAR)
                frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(frame_rgb)
                photo = ImageTk.PhotoImage(image=image)
                self.video_label.configure(image=photo)
                self.video_label.image = photo
                self.last_photo = photo

        self.detected_var.set(self.accepted_label)
        self.confidence_var.set(f"{self.confidence:.2f}")
        self._update_predictions_panel()
        self.root.after(33, self._update_loop)

    def close(self) -> None:
        try:
            if self.cap is not None:
                self.cap.release()
        finally:
            self.extractor.close()
            self.root.destroy()


def main() -> None:
    args = parse_args()
    root = tk.Tk()
    root.withdraw()
    splash = tk.Toplevel(root)
    splash.title("Launching")
    splash.geometry("520x300")
    splash.configure(bg=PALETTE["bg"])
    splash.overrideredirect(True)
    splash.update_idletasks()
    x_pos = (splash.winfo_screenwidth() - 520) // 2
    y_pos = (splash.winfo_screenheight() - 300) // 2
    splash.geometry(f"520x300+{x_pos}+{y_pos}")

    splash_card = tk.Frame(splash, bg=PALETTE["surface"], highlightthickness=1, highlightbackground=PALETTE["border"])
    splash_card.pack(fill="both", expand=True, padx=18, pady=18)
    canvas = tk.Canvas(splash_card, width=90, height=90, bg=PALETTE["surface"], highlightthickness=0)
    canvas.pack(pady=(34, 18))
    canvas.create_oval(8, 8, 82, 82, fill=PALETTE["panel"], outline=PALETTE["border"], width=2)
    canvas.create_line(32, 62, 32, 32, fill=PALETTE["brand"], width=5, capstyle=tk.ROUND)
    canvas.create_line(42, 62, 42, 24, fill=PALETTE["brand"], width=5, capstyle=tk.ROUND)
    canvas.create_line(52, 62, 52, 28, fill=PALETTE["brand"], width=5, capstyle=tk.ROUND)
    canvas.create_line(62, 62, 62, 36, fill=PALETTE["brand"], width=5, capstyle=tk.ROUND)
    canvas.create_arc(24, 45, 64, 76, start=200, extent=145, style=tk.ARC, outline=PALETTE["brand"], width=5)
    tk.Label(
        splash_card,
        text="Sign Language Translator",
        bg=PALETTE["surface"],
        fg=PALETTE["ink"],
        font=("Avenir Next", 24, "bold"),
    ).pack()
    progress = ttk.Progressbar(splash_card, mode="indeterminate", length=220)
    progress.pack()
    progress.start(10)
    splash.update()
    TranslatorApp(root, args)
    progress.stop()
    splash.destroy()
    root.deiconify()
    root.mainloop()


if __name__ == "__main__":
    main()
