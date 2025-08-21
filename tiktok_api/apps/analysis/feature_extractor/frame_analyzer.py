import os
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from .shared_models import yolo_model, clip_model, clip_preprocess, TIKTOK_PRODUCT_CLASSES
import torch
from PIL import Image
import shutil
import json
import re
import multiprocessing as mp
mp.set_start_method('spawn', force=True)
from .logger import get_logger
logger = get_logger("frame_analyzer")

class FrameAnalyzer:
    """Frame analysis: filtering, clustering, and product detection."""
    def __init__(self, config=None):
        self.logger = get_logger("FrameAnalyzer")
        self.config = config or {}
        self.yolo_model = yolo_model
        
        # Get filtering thresholds from config
        self.similarity_threshold = self.config.get('similarity_threshold', 0.8)
        self.blur_threshold = self.config.get('blur_threshold', 100)
        self.black_threshold = self.config.get('black_threshold', 30)
        self.representative_frames = self.config.get('representative_frames', 3)
        
        # Get feature extraction settings
        self.use_yolo = self.config.get('use_yolo', True)
        self.use_clip = self.config.get('use_clip', True)
        self.visual_batch_size = self.config.get('batch_size', 16)
        if 'visual' in self.config:
            self.visual_batch_size = self.config['visual'].get('batch_size', self.visual_batch_size)
        self.multimodal_batch_size = self.config.get('batch_size', 16)
        if 'multimodal' in self.config:
            self.multimodal_batch_size = self.config['multimodal'].get('batch_size', self.multimodal_batch_size)
        self.logger.debug(f"FrameAnalyzer initialized with config: {self.config}")

    def filter_similar_keyframes(self, frames: list, video_name: str, ssim_threshold: float=None) -> list:
        if ssim_threshold is None:
            ssim_threshold = self.similarity_threshold
        if not frames or len(frames) <= 1:
            return frames
        filtered_frames = []
        previous_frame = None
        for current_frame in frames:
            if previous_frame is None:
                filtered_frames.append(current_frame)
                previous_frame = current_frame
                continue
            try:
                height, width = current_frame.shape[:2]
                previous_frame_resized = cv2.resize(previous_frame, (width, height))
                current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
                previous_gray = cv2.cvtColor(previous_frame_resized, cv2.COLOR_BGR2GRAY)
                ssim_score = ssim(current_gray, previous_gray)
                if ssim_score < ssim_threshold:
                    filtered_frames.append(current_frame)
                    previous_frame = current_frame
            except Exception as e:
                filtered_frames.append(current_frame)
                previous_frame = current_frame
        return filtered_frames if isinstance(filtered_frames, list) else []

    def is_black_frame(self, image, brightness_threshold: float=None) -> bool:
        if brightness_threshold is None:
            brightness_threshold = self.black_threshold
        # 支持 numpy 数组和路径
        if isinstance(image, str):
            img = cv2.imread(image)
        else:
            img = image
        if img is None:
            return True
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mean_brightness = gray.mean()
        return bool(mean_brightness < brightness_threshold)

    def is_blurry(self, image, threshold: float=None) -> bool:
        """Return True if the image is blurry (Laplacian variance below threshold)."""
        if threshold is None:
            threshold = self.blur_threshold
        # 支持 numpy 数组和路径
        if isinstance(image, str):
            img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
        else:
            img = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if img is None:
            return True
        lap_var = cv2.Laplacian(img, cv2.CV_64F).var()
        return bool(lap_var < threshold)

    def filter_blurry_frames(self, frame_infos: list, threshold: float=50, keep_n: int=5) -> list:
        """Filter out blurry frames. If all are blurry, keep the top-n clearest frames."""
        filtered = []
        for info in frame_infos:
            if not self.is_blurry(info['frame_path'], threshold=threshold):
                filtered.append(info)
        if not filtered and frame_infos:
            # If all are blurry, keep the top-n clearest
            scored = []
            for info in frame_infos:
                img = cv2.imread(info['frame_path'], cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    lap_var = cv2.Laplacian(img, cv2.CV_64F).var()
                else:
                    lap_var = 0
                scored.append((lap_var, info))
            scored.sort(reverse=True, key=lambda x: x[0])
            filtered = [x[1] for x in scored[:min(keep_n, len(scored))]]
        return filtered if isinstance(filtered, list) else []

    def extract_yolo_features_for_keyframes(self, keyframes_dir: str, video_name: str) -> list:
        yolo_class_names = self.yolo_model.names
        frame_infos = []
        for filename in sorted(os.listdir(keyframes_dir)):
            if filename.endswith('.jpg') and filename.startswith(f'{video_name}_keyframe_'):
                frame_path = os.path.join(keyframes_dir, filename)
                if not os.path.exists(frame_path):
                    continue
                yolo_results = self.yolo_model(frame_path)
                yolo_objs = []
                for r in yolo_results:
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        cls_name = yolo_class_names.get(cls_id, str(cls_id))
                        yolo_objs.append({
                            "cls": cls_name,
                            "conf": float(box.conf[0]),
                            "xyxy": [float(x) for x in box.xyxy[0]]
                        })
                frame_infos.append({
                    "frame": filename,
                    "frame_path": frame_path,
                    "yolo_objects": yolo_objs
                })
        return frame_infos if isinstance(frame_infos, list) else []

    def is_tiktok_product_frame(self, yolo_objects: list) -> bool:
        return bool(any(obj['cls'].lower() in TIKTOK_PRODUCT_CLASSES for obj in yolo_objects))

    def filter_contentless_frames(self, frame_infos: list) -> list:
        filtered = []
        for info in frame_infos:
            if self.is_black_frame(info['frame_path']):
                continue
            filtered.append(info)
        return filtered if isinstance(filtered, list) else []

    def get_representative_frame_count(self, num_keyframes: int) -> int:
        # Always return 2-5 based on total valid frames
        if num_keyframes <= 2:
            return 2
        elif num_keyframes <= 5:
            return num_keyframes
        elif num_keyframes <= 15:
            return 3
        elif num_keyframes <= 30:
            return 4
        else:
            return 5

    def get_representative_frames(self, frames: list, video_name: str) -> list:
        if not frames:
            return []
        valid_frames = []
        for frame in frames:
            if not self.is_black_frame(frame) and not self.is_blurry(frame):
                valid_frames.append(frame)
        if not valid_frames:
            return []
        n_frames = min(self.representative_frames, len(valid_frames))
        return valid_frames[:n_frames] if isinstance(valid_frames, list) else []
    
    def _select_frames_with_clip(self, frame_paths: list, text_prompts: list, n_select: int) -> list:
        logger.debug(f"Selecting frames with CLIP for {n_select} frames.")
        """
        Use CLIP to select frames most similar to product-related text prompts.
        """
        if not frame_paths or n_select <= 0:
            logger.warning("No frame paths or n_select <= 0 in _select_frames_with_clip.")
            return []
        
        try:
            # Get CLIP model device safely
            from .shared_models import clip_model, clip_preprocess
            clip_device = next(clip_model.parameters()).device
            
            # Encode text prompts - use tokenize for text
            import clip as openai_clip
            text_tokens = openai_clip.tokenize(text_prompts).to(clip_device)
            text_features = clip_model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            # Batch encode images
            image_features = []
            valid_frame_paths = []
            
            for i in range(0, len(frame_paths), self.multimodal_batch_size):
                batch_paths = frame_paths[i:i+self.multimodal_batch_size]
                batch_images = []
                for frame_path in batch_paths:
                    if not os.path.exists(frame_path):
                        logger.warning(f"Frame path not found: {frame_path}")
                        continue
                    try:
                        # Load and preprocess image for CLIP
                        image = Image.open(frame_path).convert('RGB')
                        image_input = clip_preprocess(image)
                        batch_images.append(image_input)
                        valid_frame_paths.append(frame_path)
                    except Exception as e:
                        logger.error(f"Error processing image {frame_path}: {e}")
                        continue
                
                if not batch_images:
                    continue
                
                batch_tensor = torch.stack(batch_images).to(clip_device)
                with torch.no_grad():
                    batch_features = clip_model.encode_image(batch_tensor)
                    batch_features = batch_features / batch_features.norm(dim=-1, keepdim=True)
                    image_features.append(batch_features)
            
            if not image_features:
                logger.warning("No image features extracted in _select_frames_with_clip.")
                return frame_paths[:n_select]
            
            # Calculate similarities
            image_features = torch.cat(image_features, dim=0)
            similarities = torch.matmul(image_features, text_features.T)
            
            # Get average similarity across all prompts
            avg_similarities = similarities.mean(dim=1)
            
            # Select top n frames
            top_indices = torch.argsort(avg_similarities, descending=True)[:n_select]
            selected_frames = [valid_frame_paths[i] for i in top_indices]
            logger.info(f"Selected {len(selected_frames)} frames with CLIP.")
            return selected_frames if isinstance(selected_frames, list) else []
            
        except Exception as e:
            logger.error(f"Error in CLIP selection: {e}")
            # Fallback to simple selection
            return frame_paths[:n_select]