import os
import ffmpeg
import whisper
import torch
import torchaudio
import numpy as np
from pathlib import Path
import subprocess
import librosa
import soundfile as sf
from typing import Dict, List, Optional, Tuple, Any
import re
import json
from dataclasses import dataclass
from scipy import signal
from scipy.spatial.distance import cosine
import hashlib
from .logger import get_logger
from .shared_models import whisper_model, demucs_model, shazam_client
import multiprocessing as mp
import traceback
mp.set_start_method('spawn', force=True)
logger = get_logger("audio_processor")

@dataclass
class AudioConfig:
    """Audio processing configuration"""
    sample_rate: int = 16000
    chunk_duration: float = 30.0
    overlap_duration: float = 2.0
    vad_threshold: float = 0.2
    noise_reduce_strength: float = 0.1
    whisper_model_size: str = "large-v3"
    language: str = None  # None for auto-detection
    task: str = "transcribe"

class AudioSeparator:
    def __init__(self, config: AudioConfig):
        self.logger = get_logger("AudioSeparator")
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.logger.debug(f"AudioSeparator initialized with config: {self.config}")

    def separate_audio_sources(self, audio_np, sr) -> Dict[str, np.ndarray]:
        try:
            model = demucs_model
            if model is None:
                self.logger.warning("Demucs model is not loaded. Returning original audio.")
                return {"vocals": audio_np, "non_vocals": audio_np}
            from demucs import apply
            wav = torch.from_numpy(audio_np).to(self.device)
            sr = int(sr)
            if wav.dim() == 1:
                wav = wav.unsqueeze(0)  
            if wav.size(0) == 1: 
                wav = wav.repeat(2, 1)
            if wav.dim() == 2:
                wav = wav.unsqueeze(0)  
            with torch.no_grad():
                sources = apply.apply_model(model, wav, device=self.device)[0]
            sources_names = getattr(model, 'sources', ["drums", "bass", "other", "vocals"])
            vocals_idx = None
            for i, name in enumerate(sources_names):
                if name.lower() == "vocals":
                    vocals_idx = i
                    break
            if vocals_idx is None:
                self.logger.error("Demucs model does not provide vocals stem.")
                raise ValueError("Demucs model does not provide vocals stem.")
            non_vocals_indices = [i for i in range(len(sources_names)) if i != vocals_idx]
            vocals_audio = sources[vocals_idx]
            non_vocals_audio = sum([sources[i] for i in non_vocals_indices])
            return {"vocals": vocals_audio.cpu().numpy(), "non_vocals": non_vocals_audio.cpu().numpy()}
        except Exception as e:
            self.logger.error(f"Audio separation error: {e}")
            return {"vocals": audio_np, "non_vocals": audio_np}

class SpeechAnalyzer:
    def __init__(self, config: AudioConfig):
        self.logger = get_logger("SpeechAnalyzer")
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.logger.debug(f"SpeechAnalyzer initialized with config: {self.config}")

    def analyze_speech_content(self, audio_np, sr) -> Dict[str, Any]:
        try:
            if whisper_model is None:
                self.logger.warning("Whisper model is not loaded.")
                return {"text": "", "processed_text": "", "confidence": 0.0, "filtered": True}
            transcription_result = self._transcribe_speech(audio_np, sr)
            self.logger.error(f"DEBUG: transcription_result type: {type(transcription_result)}, value: {transcription_result}")
            if not isinstance(transcription_result, dict):
                self.logger.error(f"Transcription result is not a dict, got {type(transcription_result)}: {transcription_result}")
                return {"text": "", "processed_text": "", "confidence": 0.0, "filtered": True}
            confidence = float(transcription_result.get("confidence", 0.0))
            text = transcription_result.get("text", "")
            self.logger.error(f"DEBUG: text type: {type(text)}, value: {text}")
            if not isinstance(text, str):
                text = str(text)
            processed_text = self._post_process_text(text)
            self.logger.error(f"DEBUG: processed_text type: {type(processed_text)}, value: {processed_text}")
            return {
                "text": text,
                "processed_text": processed_text,
                "confidence": confidence,
                "filtered": False
            }
        except Exception as e:
            self.logger.error(f"Speech analysis error: {e}")
            self.logger.error(traceback.format_exc())
            return {"text": "", "processed_text": "", "confidence": 0.0, "filtered": False}
    
    def _transcribe_speech(self, audio_np, sr) -> Dict:
        try:
            import numpy as np
            if audio_np is None or len(audio_np) == 0 or np.all(audio_np == 0):
                self.logger.error("Audio data is empty or all zeros, skipping transcription.")
                return {"text": "", "segments": [], "language": "en", "confidence": 0.0}
            options = {
                "task": self.config.task,
                "fp16": False,
                "condition_on_previous_text": True,
                "temperature": 0.0,
                "compression_ratio_threshold": 2.4,
                "logprob_threshold": -1.0,
                "no_speech_threshold": 0.6,
                "language": "en"
            }
            if self.config.language and self.config.language.lower() not in ["auto", "null", ""]:
                options["language"] = self.config.language
            result = whisper_model.transcribe(audio_np, **options)
            self.logger.error(f"DEBUG: whisper_model.transcribe returned type: {type(result)}, value: {result}")
            # 关键修复：如果是list，转成dict
            if isinstance(result, list):
                self.logger.error(f"Whisper model returned list, converting to dict: {result}")
                result = {"segments": result, "text": "", "language": "en"}
            if not isinstance(result, dict):
                self.logger.error(f"Whisper model returned non-dict: {type(result)}: {result}")
                return {"text": "", "segments": [], "language": "en", "confidence": 0.0}
            segments = result.get("segments", [])
            self.logger.error(f"DEBUG: segments type: {type(segments)}, value: {segments}")
            confidence = self._calculate_transcription_confidence(segments)
            return {
                **result,
                "confidence": confidence,
                "filtered": False
            } if isinstance(result, dict) else {"text": "", "segments": [], "language": "en", "confidence": 0.0}
        except Exception as e:
            self.logger.error(f"Speech transcription error: {e}")
            self.logger.error(traceback.format_exc())
            return {"text": "", "segments": [], "language": "en", "confidence": 0.0}
    
    def _calculate_transcription_confidence(self, segments: List[Dict]) -> float:
        """Calculate overall confidence score from segments"""
        try:
            self.logger.error(f"DEBUG: _calculate_transcription_confidence segments type: {type(segments)}, value: {segments}")
            if not isinstance(segments, list):
                segments = []
            if not segments:
                return 0.0
            confidences = []
            for segment in segments:
                self.logger.error(f"DEBUG: segment type: {type(segment)}, value: {segment}")
                if not isinstance(segment, dict):
                    continue
                avg_logprob = segment.get("avg_logprob", -1.0)
                confidence = max(0.0, min(1.0, (avg_logprob + 1.0) / 2.0))
                confidences.append(confidence)
            return np.mean(confidences) if confidences else 0.0
        except Exception as e:
            self.logger.error(f"Error calculating confidence: {e}")
            self.logger.error(traceback.format_exc())
            return 0.0
    
    def _post_process_text(self, text: str) -> str:
        try:
            # Simple garbage text filter - only keep English letters, numbers, and common symbols
            allowed_chars = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?;:()[]{}@#$%^&*+-=_<>/"\'\\|~`')
            filtered_text = ''.join(char for char in text if char in allowed_chars)
            
            # Remove excessive spaces
            filtered_text = ' '.join(filtered_text.split())
            
            # Basic text cleaning
            filler_patterns = [
                r'\b(um|uh|er|ah|hmm|mm|mhm|uh-huh|uh-uh)\b',
                r'\b(like|you know|i mean|basically|actually|literally)\b',
                r'\b(so|well|right|okay|ok)\b',
                r'\s+',
            ]
            
            for pattern in filler_patterns:
                filtered_text = re.sub(pattern, ' ', filtered_text, flags=re.IGNORECASE)
            
            error_corrections = {
                r'\b(its|it\'s)\b': "it's",
                r'\b(they\'re|their|there)\b': "they're",
                r'\b(you\'re|your)\b': "you're",
                r'\b(we\'re|were)\b': "we're",
                r'\b(can\'t|cant)\b': "can't",
                r'\b(won\'t|wont)\b': "won't",
                r'\b(don\'t|dont)\b': "don't",
            }
            
            for pattern, replacement in error_corrections.items():
                filtered_text = re.sub(pattern, replacement, filtered_text, flags=re.IGNORECASE)
            
            filtered_text = ' '.join(filtered_text.split())
            if filtered_text and not filtered_text.endswith(('.', '!', '?')):
                filtered_text += '.'
            
            return filtered_text
            
        except Exception as e:
            self.logger.error(f"Text post-processing error: {e}")
            self.logger.error(traceback.format_exc())
            return text

class MusicAnalyzer:
    def __init__(self, config: AudioConfig):
        self.logger = get_logger("MusicAnalyzer")
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.logger.debug(f"MusicAnalyzer initialized with config: {self.config}")

    def analyze_music_copyright(self, audio_np, sr) -> Dict[str, Any]:
        try:
            if shazam_client is not None:
                import asyncio
                import tempfile
                import soundfile as sf
                async def recognize_audio():
                    # 如果 audio_np 是 numpy array，写成临时 wav 文件
                    if isinstance(audio_np, np.ndarray):
                        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmpfile:
                            sf.write(tmpfile.name, audio_np, sr)
                            return await shazam_client.recognize(tmpfile.name)
                    else:
                        return await shazam_client.recognize(audio_np)
                try:
                    loop = asyncio.get_event_loop()
                    if loop.is_running():
                        import nest_asyncio
                        nest_asyncio.apply()
                        task = asyncio.ensure_future(recognize_audio())
                        shazam_result = loop.run_until_complete(task)
                    else:
                        shazam_result = loop.run_until_complete(recognize_audio())
                except Exception as e:
                    self.logger.warning(f"Asyncio fallback: {e}")
                    shazam_result = {}
            else:
                self.logger.warning("Shazam client is not loaded.")
                shazam_result = {}
            return {"audio_fingerprint": "", "shazam_result": shazam_result} if isinstance(shazam_result, dict) else {"audio_fingerprint": "", "shazam_result": {}}
        except Exception as e:
            self.logger.error(f"Music analysis error: {e}")
            return {"audio_fingerprint": "", "shazam_result": {}}

class EventDetector:
    def __init__(self, config: AudioConfig):
        self.logger = get_logger("EventDetector")
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.logger.debug(f"EventDetector initialized with config: {self.config}")

    def detect_audio_events(self, audio_np, sr) -> List[Dict]:
        try:
            y, sr = audio_np, sr
            sr = int(sr)
            events = []
            sound_events = self._detect_sound_events(y, sr)
            events.extend(sound_events)
            music_events = self._detect_music_events(y, sr)
            events.extend(music_events)
            speech_events = self._detect_speech_events(y, sr)
            events.extend(speech_events)
            ambient_events = self._detect_ambient_events(y, sr)
            events.extend(ambient_events)
            events.sort(key=lambda x: x["start_time"])
            self.logger.info(f"Detected {len(events)} audio events in {audio_np}")
            return events if isinstance(events, list) else []
        except Exception as e:
            self.logger.error(f"Event detection error: {e}")
            return []
    
    def _detect_sound_events(self, y: np.ndarray, sr: int) -> List[Dict]:
        sr = int(sr)
        try:
            events = []
            onset_frames = librosa.onset.onset_detect(y=y, sr=sr, units='frames')
            onset_times = librosa.frames_to_time(onset_frames, sr=sr)
            for i, time in enumerate(onset_times):
                start_frame = onset_frames[i]
                end_frame = start_frame + int(0.5 * sr / 512)
                if end_frame < len(y) // 512:
                    segment = y[start_frame * 512:end_frame * 512]
                    energy = float(np.mean(librosa.feature.rms(y=segment)))
                    spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=segment, sr=sr)))
                    event_type = self._classify_sound_event(float(energy), float(spectral_centroid))
                    confidence = float(min(0.9, float(energy) * 10))
                    if confidence > 0.2:
                        events.append({
                            "type": "sound_effect",
                            "subtype": event_type,
                            "start_time": float(time),
                            "end_time": float(time + 0.5),
                            "confidence": confidence,
                            "features": {
                                "energy": float(energy),
                                "spectral_centroid": float(spectral_centroid)
                            }
                        })
            return events if isinstance(events, list) else []
        except Exception as e:
            self.logger.error(f"Sound event detection error: {e}")
            return []
    
    def _detect_music_events(self, y: np.ndarray, sr: int) -> List[Dict]:
        sr = int(sr)
        try:
            events = []
            tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
            beat_times = librosa.frames_to_time(beats, sr=sr)
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            rec_mat = librosa.segment.recurrence_matrix(chroma)
            from scipy.signal import find_peaks
            diag = np.mean(rec_mat, axis=0)
            peaks, _ = find_peaks(diag, distance=sr//512)
            segment_times = librosa.frames_to_time(peaks, sr=sr)
            for i, time in enumerate(beat_times[::4]):
                events.append({
                    "type": "music",
                    "subtype": "beat",
                    "start_time": float(time),
                    "end_time": float(time + 0.1),
                    "confidence": 0.8,
                    "features": {"tempo": float(tempo)}
                })
            for seg_time in segment_times:
                events.append({
                    "type": "music",
                    "subtype": "segment",
                    "start_time": float(seg_time),
                    "end_time": float(seg_time + 0.5),
                    "confidence": 0.7,
                    "features": {"method": "recurrence_peaks"}
                })
            return events if isinstance(events, list) else []
        except Exception as e:
            self.logger.error(f"Music event detection error: {e}")
            return []
    
    def _detect_speech_events(self, y: np.ndarray, sr: int) -> List[Dict]:
        sr = int(sr)
        try:
            events = []
            rms = librosa.feature.rms(y=y)
            rms_times = librosa.frames_to_time(range(len(rms[0])), sr=sr)
            speech_threshold = float(np.mean(rms)) * 1.5
            speech_frames = rms[0] > speech_threshold
            speech_segments = []
            start_frame = None
            for i, is_speech in enumerate(speech_frames):
                if is_speech and start_frame is None:
                    start_frame = i
                elif not is_speech and start_frame is not None:
                    speech_segments.append((start_frame, i))
                    start_frame = None
            if start_frame is not None:
                speech_segments.append((start_frame, len(speech_frames)))
            for start_frame, end_frame in speech_segments:
                start_time = rms_times[start_frame]
                end_time = rms_times[min(end_frame, len(rms_times) - 1)]
                if end_time - start_time > 0.5:
                    events.append({
                        "type": "speech",
                        "subtype": "voice",
                        "start_time": float(start_time),
                        "end_time": float(end_time),
                        "confidence": 0.7,
                        "features": {"duration": float(end_time - start_time)}
                    })
            return events if isinstance(events, list) else []
        except Exception as e:
            self.logger.error(f"Speech event detection error: {e}")
            return []
    
    def _detect_ambient_events(self, y: np.ndarray, sr: int) -> List[Dict]:
        sr = int(sr)
        try:
            events = []
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            mfcc_diff = np.diff(mfcc, axis=1)
            change_threshold = float(np.std(mfcc_diff)) * 2
            change_frames = np.where(np.mean(np.abs(mfcc_diff), axis=0) > change_threshold)[0]
            for frame in change_frames[::int(sr/2)]:
                time = librosa.frames_to_time(frame, sr=sr)
                events.append({
                    "type": "ambient",
                    "subtype": "environment_change",
                    "start_time": float(time),
                    "end_time": float(time + 0.2),
                    "confidence": 0.6,
                    "features": {"change_magnitude": float(np.mean(np.abs(mfcc_diff[:, frame])))}
                })
            return events if isinstance(events, list) else []
        except Exception as e:
            self.logger.error(f"Ambient event detection error: {e}")
            return []
    
    def _classify_sound_event(self, energy: float, spectral_centroid: float) -> str:
        energy = float(energy)
        spectral_centroid = float(spectral_centroid)
        if energy > 0.1:
            if spectral_centroid > 3000:
                return "high_frequency_impact"
            elif spectral_centroid > 1500:
                return "medium_frequency_impact"
            else:
                return "low_frequency_impact"
        else:
            return "subtle_sound"

class AudioAggregator:
    
    def __init__(self, config: AudioConfig):
        self.config = config
    
    def aggregate_results(self, 
                         preprocessed_audio: str,
                         separated_sources: Dict[str, str],
                         speech_analysis: Dict[str, Any],
                         music_analysis: Dict[str, Any],
                         audio_events: List[Dict]) -> Dict[str, Any]:
        try:
            aligned_results = self._align_timeline(
                speech_analysis, music_analysis, audio_events
            )
            
            structured_data = self._create_structured_data(
                preprocessed_audio,
                separated_sources,
                aligned_results
            )
            
            summary = self._generate_summary(structured_data)
            
            return {
                "structured_data": structured_data,
                "summary": summary,
                "metadata": {
                    "processing_time": 0,  
                    "audio_duration": self._get_audio_duration(preprocessed_audio),
                    "analysis_modules": ["preprocessor", "separator", "speech", "music", "events", "aggregator"],
                }
            } if isinstance(structured_data, dict) and isinstance(summary, dict) else {"structured_data": {}, "summary": {}, "metadata": {}}
            
        except Exception as e:
            self.logger.error(f"Result aggregation error: {e}")
            self.logger.error(traceback.format_exc())
            return {"structured_data": {}, "summary": {}, "metadata": {}}
    
    def _align_timeline(self, speech_analysis: Dict, music_analysis: Dict, audio_events: List[Dict]) -> Dict:
        try:
            if not isinstance(speech_analysis, dict):
                speech_analysis = {}
            if not isinstance(music_analysis, dict):
                music_analysis = {}
            aligned = {
                "timeline": [],
                "speech_segments": speech_analysis.get("speech_segments", []),
                "audio_events": audio_events,
                "music_features": music_analysis.get("music_features", {})
            }
            
            all_events = []
            
            for segment in speech_analysis.get("speech_segments", []):
                all_events.append({
                    "time": segment["start"],
                    "type": "speech_start",
                    "data": segment
                })
                all_events.append({
                    "time": segment["end"],
                    "type": "speech_end",
                    "data": segment
                })
            
            for event in audio_events:
                all_events.append({
                    "time": event["start_time"],
                    "type": "audio_event",
                    "data": event
                })
            
            all_events.sort(key=lambda x: x["time"])
            
            aligned["timeline"] = all_events
            return aligned if isinstance(aligned, dict) else {"timeline": [], "speech_segments": [], "audio_events": [], "music_features": {}}
            
        except Exception as e:
            self.logger.error(f"Timeline alignment error: {e}")
            self.logger.error(traceback.format_exc())
            return {"timeline": [], "speech_segments": [], "audio_events": [], "music_features": {}}
    
    def _create_structured_data(self, 
                               preprocessed_audio: str,
                               separated_sources: Dict[str, str],
                               aligned_results: Dict) -> Dict:
        try:
            speech_analysis = aligned_results.get("speech_analysis", {})
            if not isinstance(speech_analysis, dict):
                speech_analysis = {}
            music_analysis = aligned_results.get("music_analysis", {})
            if not isinstance(music_analysis, dict):
                music_analysis = {}
            return {
                "audio_info": {
                    "preprocessed_path": preprocessed_audio,
                    "separated_sources": separated_sources,
                    "duration": self._get_audio_duration(preprocessed_audio)
                },
                "speech_analysis": {
                    "transcription": speech_analysis.get("processed_text", ""),
                    "language": speech_analysis.get("language", "en"),
                    "confidence": speech_analysis.get("confidence", 0),
                    "emotion": speech_analysis.get("emotion", {}),
                    "segments": aligned_results.get("speech_segments", [])
                },
                "music_analysis": {
                    "copyright_status": music_analysis.get("copyright_status", {}),
                    "music_features": aligned_results.get("music_features", {}),
                    "detection_confidence": music_analysis.get("detection_confidence", 0)
                },
                "audio_events": aligned_results.get("audio_events", []),
                "timeline": aligned_results.get("timeline", [])
            } if isinstance(aligned_results, dict) else {}
            
        except Exception as e:
            self.logger.error(f"Structured data creation error: {e}")
            self.logger.error(traceback.format_exc())
            return {}
    
    def _generate_summary(self, structured_data: Dict) -> Dict:
        try:
            speech_analysis = structured_data.get("speech_analysis", {})
            if not isinstance(speech_analysis, dict):
                speech_analysis = {}
            music_analysis = structured_data.get("music_analysis", {})
            if not isinstance(music_analysis, dict):
                music_analysis = {}
            audio_events = structured_data.get("audio_events", [])
            
            speech_duration = sum(
                seg["end"] - seg["start"] 
                for seg in speech_analysis.get("segments", []) 
                if seg.get("speech", False)
            )
            
            event_counts = {}
            for event in audio_events:
                event_type = event.get("type", "unknown")
                event_counts[event_type] = event_counts.get(event_type, 0) + 1
            
            return {
                "total_duration": structured_data.get("audio_info", {}).get("duration", 0),
                "speech_duration": speech_duration,
                "speech_percentage": (speech_duration / structured_data.get("audio_info", {}).get("duration", 1)) * 100,
                "event_summary": event_counts,
                "copyright_warning": music_analysis.get("copyright_status", {}).get("warning", ""),
                "emotion_summary": speech_analysis.get("emotion", {}).get("emotion", "neutral"),
                "language": speech_analysis.get("language", "en")
            } if isinstance(structured_data, dict) else {}
            
        except Exception as e:
            self.logger.error(f"Summary generation error: {e}")
            self.logger.error(traceback.format_exc())
            return {}

    def _get_audio_duration(self, audio_path: str) -> float:
        try:
            y, sr = librosa.load(audio_path, sr=None)
            return float(len(y) / sr) if sr > 0 else 0.0
        except Exception as e:
            self.logger.error(f"Audio duration calculation error: {e}")
            self.logger.error(traceback.format_exc())
            return 0.0

class AdvancedAudioProcessor:
    
    def __init__(self, config: Optional[AudioConfig] = None):
        self.logger = get_logger("AdvancedAudioProcessor")
        if isinstance(config, dict):
            self.config = AudioConfig(
                sample_rate=config.get('sample_rate', 16000),
                chunk_duration=config.get('chunk_duration', 30.0),
                overlap_duration=config.get('overlap_duration', 2.0),
                vad_threshold=config.get('vad_threshold', 0.2),
                noise_reduce_strength=config.get('noise_reduce_strength', 0.1),
                whisper_model_size=config.get('whisper_model_size', 'large-v3'),
                language=config.get('language', 'auto'),
                task=config.get('task', 'transcribe')
            )
        else:
            self.config = config or AudioConfig()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.separator = AudioSeparator(self.config)
        self.speech_analyzer = SpeechAnalyzer(self.config)
        self.music_analyzer = MusicAnalyzer(self.config)
        self.event_detector = EventDetector(self.config)
        self.aggregator = AudioAggregator(self.config)
        self.logger.info(f"AdvancedAudioProcessor initialized on device: {self.device}")
    
    def process_audio_for_video(self, video_path: str) -> Dict[str, Any]:
        import time
        import numpy as np
        start_time = time.time()
        timings = {}
        try:
            t0 = time.time()
            import librosa
            audio_np, sr = librosa.load(video_path, sr=self.config.sample_rate, mono=True)
            self.logger.error(f"librosa.load audio_np shape: {getattr(audio_np, 'shape', None)}, dtype: {getattr(audio_np, 'dtype', None)}, mean: {np.mean(audio_np)}, max: {np.max(audio_np)}, min: {np.min(audio_np)}")
            timings['extract_audio'] = time.time() - t0
            t0 = time.time()
            separated_sources = self.separator.separate_audio_sources(audio_np, sr)
            vocals_audio = separated_sources.get('vocals', audio_np)
            self.logger.error(f"Demucs vocals_audio shape: {getattr(vocals_audio, 'shape', None)}, dtype: {getattr(vocals_audio, 'dtype', None)}, mean: {np.mean(vocals_audio)}, max: {np.max(vocals_audio)}, min: {np.min(vocals_audio)}")
            # 保证 Whisper 输入为 1D float32
            if isinstance(vocals_audio, np.ndarray) and vocals_audio.ndim > 1:
                vocals_audio = vocals_audio[0]
            vocals_audio = vocals_audio.astype(np.float32)
            self.logger.error(f"Whisper input vocals_audio shape: {getattr(vocals_audio, 'shape', None)}, dtype: {getattr(vocals_audio, 'dtype', None)}, mean: {np.mean(vocals_audio)}, max: {np.max(vocals_audio)}, min: {np.min(vocals_audio)}")
            t0 = time.time()
            speech_analysis = self.speech_analyzer.analyze_speech_content(vocals_audio, sr)
            timings['analyze_speech_content'] = time.time() - t0
            if not isinstance(speech_analysis, dict):
                self.logger.error(f"speech_analysis is not a dict, got {type(speech_analysis)}: {speech_analysis}")
                speech_analysis = {}
            speech_confidence = speech_analysis.get("confidence", 0.0)
            speech_text = speech_analysis.get("processed_text", "")
            t0 = time.time()
            music_analysis = self.music_analyzer.analyze_music_copyright(audio_np, sr)
            timings['analyze_music_copyright'] = time.time() - t0
            if not isinstance(music_analysis, dict):
                self.logger.error(f"music_analysis is not a dict, got {type(music_analysis)}: {music_analysis}")
                music_analysis = {}
            processing_time = time.time() - start_time
            aggregated_results = {
                "metadata": {
                    "processing_time": processing_time,
                    "step_timings": timings
                },
                "speech_text": speech_text,
                "speech_confidence": speech_confidence,
                "speech_filtered": False,
                "music_title": music_analysis.get("music_title", ""),
                "music_artist": music_analysis.get("music_artist", "")
            }
            return aggregated_results if isinstance(aggregated_results, dict) else {"error": "processing failed"}
        except Exception as e:
            self.logger.error(f"Audio processing error: {e}")
            self.logger.error(traceback.format_exc())
            return {"error": str(e)}

    def extract_audio(self, video_path: str, output_path: str) -> str:
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            command = [
                'ffmpeg', '-i', video_path, '-vn', '-acodec', 'pcm_s16le',
                '-ar', str(self.config.sample_rate), '-ac', '1', '-y', output_path
            ]
            
            result = subprocess.run(command, capture_output=True, text=True)
            
            if result.returncode == 0:
                return str(output_path) if output_path else ""
            else:
                self.logger.error(f"FFmpeg error: {result.stderr}")
                return output_path  
                
        except Exception as e:
            self.logger.error(f"Audio extraction error: {e}")
            self.logger.error(traceback.format_exc())
            return output_path if output_path is not None else ""

    def _save_results(self, output_dir: str, video_name: str, results: Dict):
        try:
            json_path = os.path.join(output_dir, 'audio_analysis_results.json')
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            speech_text = None
            if isinstance(results, dict):
                if "speech_text" in results:
                    speech_text = results["speech_text"]
                elif "structured_data" in results and "speech_analysis" in results["structured_data"]:
                    speech_text = results["structured_data"]["speech_analysis"].get("transcription", "")
            txt_path = os.path.join(output_dir, 'speech_transcription.txt')
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(speech_text or "")
            self.logger.info(f"Results saved to: {output_dir}")
        except Exception as e:
            self.logger.error(f"Error saving results: {e}")
            self.logger.error(traceback.format_exc())
    
    def has_speech(self, audio_path: str) -> bool:
        import librosa
        audio_np, sr = librosa.load(audio_path, sr=self.config.sample_rate, mono=True)
        speech_analysis = self.speech_analyzer.analyze_speech_content(audio_np, sr)
        return bool(len(speech_analysis.get("speech_segments", [])) > 0)
    
    def speech_to_text(self, audio_path: str) -> str:
        import librosa
        audio_np, sr = librosa.load(audio_path, sr=self.config.sample_rate, mono=True)
        speech_analysis = self.speech_analyzer.analyze_speech_content(audio_np, sr)
        return str(speech_analysis.get("processed_text", ""))
    
    def save_speech_text(self, video_output_dir: str, speech_text: str):
        txt_file_path = os.path.join(video_output_dir, 'speech_text.txt')
        try:
            with open(txt_file_path, 'w', encoding='utf-8') as f:
                f.write(speech_text)
            self.logger.info(f"Speech text saved to: {txt_file_path}")
        except Exception as e:
            self.logger.error(f"Error saving speech text: {e}")
            self.logger.error(traceback.format_exc())

    def read_speech_text(self, txt_path: str) -> str:
        if not txt_path or not os.path.exists(txt_path):
            return ""
        try:
            with open(txt_path, 'r', encoding='utf-8') as f:
                return str(f.read().strip())
        except Exception as e:
            self.logger.error(f"Error reading speech text: {e}")
            self.logger.error(traceback.format_exc())
            return "" 

class AudioProcessor(AdvancedAudioProcessor):
    pass 