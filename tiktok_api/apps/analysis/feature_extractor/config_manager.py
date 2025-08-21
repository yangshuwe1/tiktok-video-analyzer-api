import yaml
import os
from typing import Dict, Any, Optional
from pathlib import Path
from django.conf import settings

class ConfigManager:
    """Configuration manager for TikTok video feature extraction"""
    
    def __init__(self, config_path: str = None):
        """
        Initialize configuration manager
        
        Args:
            config_path: Path to the configuration file
        """
        self.config = self._load_config()
        self._validate_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            if hasattr(settings, 'TIKTOK_CONFIG'):
                return settings.TIKTOK_CONFIG
            base_dir = os.path.dirname(os.path.abspath(__file__))
            config_path = os.path.join(base_dir, "config/config.yml")
            if not os.path.exists(config_path):
                raise FileNotFoundError(f"Configuration file not found: {config_path}")
            
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            return config
            
        except Exception as e:
            from .logger import get_logger
            logger = get_logger("config_manager")
            logger.error(f"Error loading configuration: {e}")
            return self._get_default_config()
    
    def _override_with_env(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Override configuration values with environment variables"""
        env_mappings = {
            'BATCH_SIZE': ('processing', 'batch_size'),
            'SAMPLE_RATE': ('features', 'audio', 'sample_rate'),
            'WHISPER_MODEL_SIZE': ('models', 'whisper', 'model_size'),
            'LOG_LEVEL': ('logging', 'level'),
        }
        
        for env_var, config_path in env_mappings.items():
            env_value = os.getenv(env_var)
            if env_value is not None:
                current = config
                for key in config_path[:-1]:
                    if key not in current:
                        current[key] = {}
                    current = current[key]
                
                key = config_path[-1]
                if isinstance(current.get(key), int):
                    current[key] = int(env_value)
                elif isinstance(current.get(key), float):
                    current[key] = float(env_value)
                elif isinstance(current.get(key), list):
                    current[key] = [int(x.strip()) for x in env_value.split(',')]
                else:
                    current[key] = env_value
        
        return config
    
    def _validate_config(self):
        """Validate configuration structure and values"""
        required_sections = ['processing', 'features', 'models', 'output', 'logging']
        
        for section in required_sections:
            if section not in self.config:
                raise ValueError(f"Missing required configuration section: {section}")
        
        if self.config['processing']['batch_size'] <= 0:
            raise ValueError("batch_size must be positive")
    
    def _setup_logging(self):
        """Setup logging based on configuration"""
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        log_config = self.config['logging']
        log_dir = os.path.join(BASE_DIR, os.path.dirname(log_config['log_file']))
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration if file loading fails"""
        return {
            'processing': {
                'batch_size': 10,
                'enable_progress_bar': True,
                'save_intermediate_results': False
            },
            'features': {
                'audio': {
                    'enabled': True,
                    'sample_rate': 16000,
                    'chunk_duration': 30.0,
                    'overlap_duration': 2.0,
                    'vad_threshold': 0.2,
                    'noise_reduce_strength': 0.1,
                    'extract_vocals': True,
                    'transcribe_speech': True,
                    'detect_music': True,
                    'detect_events': True
                },
                'visual': {
                    'enabled': True,
                    'extract_keyframes': True,
                    'extract_highlights': True,
                    'frame_rate': 1,
                    'max_frames': 50
                },
                'multimodal': {
                    'enabled': True,
                    'use_yolo': True,
                    'use_blip': True,
                    'use_clip': True,
                    'use_gpt4o': False,  # Disabled GPT4O to avoid additional costs
                    'representative_frames': 5
                }
            },
            'models': {
                'yolo': {
                    'model_path': 'models/yolov8s-world.pt',
                    'confidence_threshold': 0.5,
                    'fallback_model': 'models/yolov8x.pt'
                },
                'whisper': {
                    'model_size': 'large-v3',
                    'language': None,
                    'task': 'transcribe'
                },
                'demucs': {
                    'model_name': 'htdemucs'
                },
                'blip': {
                    'model_name': 'Salesforce/blip-image-captioning-base'
                },
                'clip': {
                    'model_name': 'ViT-B/32'
                },
                'gpt4o': {
                    'model_name': 'gpt-4o-mini',  # Changed from gpt-4o to gpt-4o-mini
                    'max_tokens': 512,
                    'temperature': 0.1,
                    'input_price_per_1k': 0.0006,  # Updated pricing for gpt-4o-mini
                    'output_price_per_1k': 0.0024,  # Updated pricing for gpt-4o-mini
                    'prompts': {
                        'image_analysis': 'Analyze this TikTok video frame and provide a detailed description of what you see. Focus on products, people, actions, and any text visible in the image. Return a JSON response with the following structure: {"description": "detailed visual description", "primary_category": "main product category", "secondary_category": "sub-category", "tertiary_category": "specific product type", "confidence": 0.95}',
                        'product_detection': 'Identify any products, brands, or commercial items visible in this image. Focus on items that could be sold or promoted. Return a JSON response with: {"products": ["product1", "product2"], "brands": ["brand1", "brand2"], "commercial_intent": true/false, "confidence": 0.95}',
                        'content_analysis': 'Analyze the content of this TikTok frame for commercial intent, product placement, and promotional elements. Return a JSON response with: {"commercial_content": true/false, "product_placement": true/false, "promotional_elements": ["element1", "element2"], "target_audience": "audience description", "confidence": 0.95}'
                    }
                }
            },
            'output': {
                'save_frames': False,
                'save_audio': False,
                'output_format': ['csv', 'json'],
                'output_dir': 'data/results',
                'create_video_subdirs': True
            },
            'logging': {
                'level': 'INFO',
                'log_file': 'logs/processing.log',
                'enable_console_output': True
            }
        }
    
    def get(self, *keys, default=None):
        """
        Get configuration value using dot notation
        
        Args:
            *keys: Configuration keys (e.g., 'processing', 'batch_size')
            default: Default value if key doesn't exist
            
        Returns:
            Configuration value
        """
        current = self.config
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        return current
    
    def get_processing_config(self) -> Dict[str, Any]:
        """Get processing configuration"""
        return self.config['processing']
    
    def get_audio_config(self) -> Dict[str, Any]:
        """Get audio processing configuration"""
        return self.config['features']['audio']
    
    def get_visual_config(self) -> Dict[str, Any]:
        """Get visual processing configuration"""
        return self.config['features']['visual']
    
    def get_multimodal_config(self) -> Dict[str, Any]:
        """Get multimodal processing configuration"""
        return self.config['features']['multimodal']
    
    def get_model_config(self, model_name: str) -> Dict[str, Any]:
        """Get specific model configuration"""
        return self.config['models'].get(model_name, {})
    
    def get_output_config(self) -> Dict[str, Any]:
        """Get output configuration"""
        return self.config['output']
    
    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration"""
        return self.config['logging']
    
    def is_feature_enabled(self, feature_name: str) -> bool:
        """Check if a feature is enabled"""
        return self.config['features'].get(feature_name, {}).get('enabled', False)
    
    def update_config(self, updates: Dict[str, Any]):
        """
        Update configuration with new values
        
        Args:
            updates: Dictionary of configuration updates
        """
        def deep_update(d, u):
            for k, v in u.items():
                if isinstance(v, dict):
                    d[k] = deep_update(d.get(k, {}), v)
                else:
                    d[k] = v
            return d
        
        self.config = deep_update(self.config, updates)
        self._validate_config()
    
    def save_config(self, output_path: Optional[str] = None):
        """
        Save current configuration to file
        
        Args:
            output_path: Output path (defaults to original config path)
        """
        if output_path is None:
            output_path = self.config_path
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, default_flow_style=False, indent=2)
    
    def print_config(self):
        """Print current configuration"""
        from .logger import get_logger
        logger = get_logger("config_manager")
        logger.info("Current Configuration:")
        logger.info(yaml.dump(self.config, default_flow_style=False, indent=2))

# Global configuration instance
config_manager = None

def get_config() -> ConfigManager:
    """Get global configuration instance"""
    global config_manager
    if config_manager is None:
        config_manager = ConfigManager()
    return config_manager 