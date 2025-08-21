import os
import ffmpeg
import hashlib
import re
import subprocess
import json
from .logger import get_logger
import multiprocessing as mp
mp.set_start_method('spawn', force=True)
logger = get_logger("video_processor")

class VideoProcessor:
    """Video processing: metadata extraction and keyframe extraction."""
    def __init__(self, config=None):
        self.logger = get_logger("VideoProcessor")
        self.config = config or {}
        self.frame_rate = self.config.get('frame_rate', 1)
        self.max_frames = self.config.get('max_frames', 50)
        self.should_extract_keyframes = self.config.get('extract_keyframes', True)
        self.should_extract_highlights = self.config.get('extract_highlights', True)
        self.logger.debug(f"VideoProcessor initialized with config: {self.config}")

    def get_video_metadata(self, video_path: str) -> dict:
        self.logger.info(f"Extracting metadata for video: {video_path}")
        try:
            probe = ffmpeg.probe(video_path)
            video_info = next(s for s in probe['streams'] if s['codec_type'] == 'video')
            duration = float(probe['format']['duration'])
            width = int(video_info['width'])
            height = int(video_info['height'])
            if 'r_frame_rate' in video_info:
                frame_rate_str = video_info['r_frame_rate']
                if '/' in frame_rate_str:
                    num, den = map(int, frame_rate_str.split('/'))
                    frame_rate = num / den if den != 0 else 0
                else:
                    frame_rate = float(frame_rate_str)
            else:
                frame_rate = 0
            file_size = int(probe['format']['size'])
            self.logger.debug(f"Metadata extracted: duration={duration}, width={width}, height={height}, frame_rate={frame_rate}, file_size={file_size}")
            return {
                'duration': float(duration),
                'width': int(width),
                'height': int(height),
                'frame_rate': float(frame_rate),
                'file_size': int(file_size)
            }
        except Exception as e:
            self.logger.error(f"Error extracting metadata from {video_path}: {e}")
            return {
                'duration': 0,
                'width': 0,
                'height': 0,
                'frame_rate': 0,
                'file_size': 0
            }

    def extract_speech_highlight_frames(self, video_path: str, output_dir: str, speech_segments: list, confidence_threshold: float=0.7) -> list:
        highlight_times = []
        for seg in speech_segments:
            if seg.get('confidence', 0) >= confidence_threshold:
                t = (seg['start'] + seg['end']) / 2
                highlight_times.append(t)
        highlight_files = []
        for idx, t in enumerate(highlight_times):
            out_path = os.path.join(output_dir, f"speech_highlight_{idx:03d}_{t:.2f}.jpg")
            try:
                (
                    ffmpeg
                    .input(video_path, ss=t)
                    .output(out_path, vframes=1)
                    .run(capture_stdout=True, capture_stderr=True, overwrite_output=True)
                )
                highlight_files.append({'file': out_path, 'timestamp': t})
            except Exception as e:
                self.logger.error(f"Error extracting speech highlight frame at {t}s: {e}")
        return highlight_files if isinstance(highlight_files, list) else []

    def extract_keyframes(self, video_path: str, speech_segments=None) -> tuple:
        import cv2
        cap = cv2.VideoCapture(video_path)
        frames = []
        frame_count = 0
        max_frames = self.max_frames
        while cap.isOpened() and frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
            frame_count += 1
        cap.release()
        return frames, int(len(frames)) 