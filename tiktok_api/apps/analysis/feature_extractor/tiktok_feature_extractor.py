import os
import pandas as pd
import time
from tqdm import tqdm
from .audio_processor import AudioProcessor
from .video_processor import VideoProcessor
from .frame_analyzer import FrameAnalyzer
from .multimodal_extractor import MultimodalExtractor
from .config_manager import get_config
from concurrent.futures import ProcessPoolExecutor, as_completed
from .logger import get_logger, log_time
import multiprocessing as mp
import cv2
import tempfile
mp.set_start_method('spawn', force=True)
logger = get_logger("tiktok_feature_extractor")

class TikTokFeatureExtractor:
    """Main controller for TikTok video feature extraction with GPT4O integration."""
    def __init__(self, config=None):
        """
        Initialize the feature extractor with configuration
        
        Args:
            config: Configuration manager instance or None to use default
        """
        self.logger = get_logger("TikTokFeatureExtractor")
        self.config = config or get_config()
        
        # Initialize processors with their respective configurations
        self.audio_processor = AudioProcessor(self.config.get_audio_config())
        self.video_processor = VideoProcessor(self.config.get_visual_config())
        self.frame_analyzer = FrameAnalyzer(self.config.get_multimodal_config())
        self.multimodal_extractor = MultimodalExtractor({
            "yolo": self.config.get_model_config("yolo"),
            "blip": self.config.get_model_config("blip"),
            "clip": self.config.get_model_config("clip"),
            "gpt4o": self.config.get_model_config("gpt4o"),
        })
        
        # Get processing configuration
        self.processing_config = self.config.get_processing_config()
        self.output_config = self.config.get_output_config()

    @log_time("extract_video_features")
    def extract_video_features(self, video_path):
        import time
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        features = {
            'video_name': video_name,
            'video_path': video_path,
            'duration': 0,
            'width': 0,
            'height': 0,
            'frame_rate': 0,
            'file_size': 0,
            'uploaded_at': None,
            'has_speech': False,
            'speech_text': '',
            'keyframe_count': 0,
            'representative_frame_count': 0,
            'video_description': '',
            'primary_category': '',
            'secondary_category': '',
            'tertiary_category': '',
            'processing_time': 0,
            'step_timings': {}
        }
        step_timings = {}
        try:
            total_start_time = time.time()
            t0 = time.time()
            metadata = self.video_processor.get_video_metadata(video_path)
            step_timings['get_video_metadata'] = time.time() - t0
            features.update(metadata)
            t0 = time.time()
            audio_results = self.audio_processor.process_audio_for_video(video_path)
            step_timings['process_audio_for_video'] = time.time() - t0
            features.update(audio_results)
            speech_segments = None
            if isinstance(audio_results, dict):
                structured_data = audio_results.get('structured_data', {})
                if not isinstance(structured_data, dict):
                    structured_data = {}
                speech_analysis = structured_data.get('speech_analysis', {})
                if not isinstance(speech_analysis, dict):
                    speech_analysis = {}
                speech_segments = speech_analysis.get('segments', [])
            t0 = time.time()
            if self.config.is_feature_enabled('visual'):
                frames, keyframe_count = self.video_processor.extract_keyframes(video_path, speech_segments=speech_segments)
                features['keyframe_count'] = keyframe_count
            else:
                frames = []
                keyframe_count = 0
                features['keyframe_count'] = 0
            step_timings['extract_keyframes'] = time.time() - t0
            if keyframe_count > 0:
                t0 = time.time()
                filtered_frames = self.frame_analyzer.filter_similar_keyframes(frames, video_name)
                step_timings['filter_similar_keyframes'] = time.time() - t0
                t0 = time.time()
                representative_frames = self.frame_analyzer.get_representative_frames(filtered_frames, video_name)
                features['representative_frame_count'] = len(representative_frames)
                step_timings['get_representative_frames'] = time.time() - t0
                t0 = time.time()
                multimodal_config = self.config.get_multimodal_config()
                use_gpt4o = multimodal_config.get('use_gpt4o', False)
                if use_gpt4o:
                    frame_paths = []
                    for idx, frame in enumerate(representative_frames):
                        tmp_path = os.path.join(tempfile.gettempdir(), f"{video_name}_representative_{idx}.jpg")
                        cv2.imwrite(tmp_path, frame)
                        frame_paths.append(tmp_path)
                    multimodal_results = self.multimodal_extractor._analyze_video_frames_batch(
                        frame_paths,
                        video_name=video_name,
                        audio_transcript=audio_results.get('speech_text', '')
                    )
                    step_timings['extract_gpt4o_features'] = time.time() - t0
                    if multimodal_results:
                        features.update(multimodal_results)
                        features['multimodal_results'] = multimodal_results
                    # 自动清理临时图片
                    for path in frame_paths:
                        try:
                            os.remove(path)
                        except Exception:
                            pass
                else:
                    step_timings['extract_gpt4o_features'] = 0.0
                    features.update({
                        'video_description': '',
                        'primary_category': 'Unknown',
                        'secondary_category': 'Unknown',
                        'tertiary_category': 'Unknown'
                    })
            total_time = time.time() - total_start_time
            features['processing_time'] = total_time
            features['step_timings'] = step_timings
        except Exception as e:
            self.logger.error(f"Error processing video {video_path}: {e}")
            import traceback
            traceback.print_exc()
        return features

    @log_time("extract_features_from_folder")
    def extract_features_from_folder(self, video_folder, output_folder, csv_output_path=None, parallel=None, max_workers=None):
        video_files = []
        for file in os.listdir(video_folder):
            if file.lower().endswith('.mp4'):
                video_files.append(file)
        
        self.logger.info(f"Found {len(video_files)} video files to process")
        
        if not video_files:
            self.logger.warning("No video files found!")
            return pd.DataFrame()
        batch_size = self.processing_config.get('batch_size', 10)
        enable_progress_bar = self.processing_config.get('enable_progress_bar', True)
        if parallel is None:
            parallel = self.processing_config.get('parallel', False)
        if max_workers is None:
            max_workers = self.processing_config.get('max_workers', None)
        
        all_features = []
        
        # 禁用并发，全部串行处理，适配solo pool和GPU环境
        if enable_progress_bar:
            iterator = tqdm(video_files, desc='Processing videos')
        else:
            iterator = video_files
        for video_file in iterator:
            video_path = os.path.join(video_folder, video_file)
            video_name = os.path.splitext(video_file)[0]
            if self.output_config.get('create_video_subdirs', True):
                video_output_dir = os.path.join(output_folder, video_name)
            else:
                video_output_dir = output_folder
            features = self.extract_video_features(video_path)
            all_features.append(features)
        
        df = pd.DataFrame(all_features)
        if not df.empty:
            output_formats = self.output_config.get('output_format', ['csv'])
            if 'csv' in output_formats and csv_output_path:
                df.to_csv(csv_output_path, index=False, encoding='utf-8')
                self.logger.info(f"CSV results saved to: {csv_output_path}")
            if 'json' in output_formats:
                json_path = csv_output_path.replace('.csv', '.json') if csv_output_path else 'results.json'
                df.to_json(json_path, orient='records', indent=2)
                self.logger.info(f"JSON results saved to: {json_path}")
        return df

    @staticmethod
    def _extract_video_features_static(video_path, config):
        extractor = TikTokFeatureExtractor(config)
        return extractor.extract_video_features(video_path)

    def extract_features_from_single_video(self, video_path, output_folder, csv_output_path=None):
        """Extract features from a single video."""
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        video_output_dir = os.path.join(output_folder, video_name)
        
        features = self.extract_video_features(video_path)
        
        # Create DataFrame
        df = pd.DataFrame([features])
        
        # Save to CSV if path provided
        if csv_output_path and not df.empty:
            df.to_csv(csv_output_path, index=False, encoding='utf-8')
            self.logger.info(f"\nResults saved to: {csv_output_path}")
        
        return df