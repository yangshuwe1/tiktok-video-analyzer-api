import os
from PIL import Image
import torch
import numpy as np
import pandas as pd
import json
import re
import multiprocessing as mp
mp.set_start_method('spawn', force=True)
from datetime import datetime
from django.utils import timezone
from .shared_models import (
    yolo_model, blip_processor, blip_model, clip_model, clip_preprocess,
    gpt4o_config, TIKTOK_CATEGORIES, calc_gpt4o_price, image_to_data_url
)
from .image_compressor import ImageCompressor
import time
from .logger import get_logger
import openai
logger = get_logger("multimodal_extractor")

class MultimodalExtractor:
    """Enhanced multimodal feature extraction using all available models effectively."""
    def __init__(self, config=None):
        self.logger = get_logger("MultimodalExtractor")
        self.config = config or {}
        self.yolo_config = self.config.get("yolo", {})
        self.blip_config = self.config.get("blip", {})
        self.clip_config = self.config.get("clip", {})
        # Use GPT4O config from shared_models (this loads from config.yml)
        self.gpt4o_config = self.config.get("gpt4o", {})
        self.yolo_model = yolo_model
        self.blip_processor = blip_processor
        self.blip_model = blip_model
        self.clip_model = clip_model
        self.clip_preprocess = clip_preprocess
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tiktok_categories = TIKTOK_CATEGORIES
        self.visual_batch_size = (
            self.config.get('visual', {}).get('batch_size',
                self.config.get('batch_size', 16))
        )
        self.multimodal_batch_size = (
            self.config.get('multimodal', {}).get('batch_size',
                self.config.get('batch_size', 16))
        )
        # Initialize image compressor for token optimization
        image_compression_config = self.config.get('multimodal', {}).get('image_compression', {})
        self.image_compressor = ImageCompressor(image_compression_config)
        
        self.logger.debug(f"MultimodalExtractor initialized with config: {self.config}")
        self.logger.info(f"GPT4O config loaded: {self.gpt4o_config is not None}")
        if self.gpt4o_config:
            self.logger.info(f"GPT4O prompt length: {len(self.gpt4o_config.get('prompt', ''))} characters")
        self.logger.info(f"Image compressor initialized: {self.image_compressor is not None}")
        if self.image_compressor:
            self.logger.info(f"Image compression config: max_dimension={self.image_compressor.max_dimension}, quality={self.image_compressor.quality}")
        if self.yolo_model is None:
            self.logger.warning("YOLO model is not loaded.")
        if self.blip_model is None:
            self.logger.warning("BLIP model is not loaded.")
        if self.clip_model is None:
            self.logger.warning("CLIP model is not loaded.")
        if self.gpt4o_config is None:
            self.logger.warning("GPT4O configuration is not loaded.")

    def extract_comprehensive_features(self, image_path, ocr_text="", audio_text="") -> dict:
        """
        Extract comprehensive features using all available models.
        Returns detailed analysis with proper categorization.
        """
        try:
            # Step 1: Extract features from all models
            if not os.path.exists(image_path): logger.warning(f"Warning: file does not exist: {image_path}"); return {}
            yolo_objects = self._extract_yolo_features(image_path)
            blip_caption = self._extract_blip_caption(image_path)
            clip_embedding = self._extract_clip_embedding(image_path)
            
            # Step 2: Use GPT4O for intelligent analysis with all context
            analysis_result = self._analyze_with_gpt4o_enhanced(
                image_path, yolo_objects, blip_caption, ocr_text, audio_text
            )
            
            return analysis_result if isinstance(analysis_result, dict) else {}
            
        except Exception as e:
            logger.error(f"Error in comprehensive feature extraction: {e}")
            return self._create_fallback_result(image_path, ocr_text, audio_text)

    def extract_comprehensive_features_batch(self, image_paths, ocr_texts=None, audio_texts=None) -> list:
        """
        Batch extract comprehensive features for a list of images.
        """
        if ocr_texts is None:
            ocr_texts = [""] * len(image_paths)
        if audio_texts is None:
            audio_texts = [""] * len(image_paths)
        # Batch YOLO
        yolo_objects_batch = self._extract_yolo_features_batch(image_paths)
        # Batch BLIP
        blip_captions_batch = self._extract_blip_caption_batch(image_paths)
        # Batch CLIP
        clip_embeddings_batch = self._extract_clip_embedding_batch(image_paths)
        # Combine results
        results = []
        for i, image_path in enumerate(image_paths):
            # Optionally, GPT4O or fallback per image
            analysis_result = self._analyze_with_gpt4o_enhanced(
                image_path,
                yolo_objects_batch[i],
                blip_captions_batch[i],
                ocr_texts[i],
                audio_texts[i]
            )
            results.append(analysis_result)
        return results if isinstance(results, list) else []

    def _extract_yolo_features_batch(self, image_paths) -> list:
        self.logger.info(f"Running YOLO batch inference on {len(image_paths)} images.")
        all_objects = []
        for i in range(0, len(image_paths), self.visual_batch_size):
            batch_paths = image_paths[i:i+self.visual_batch_size]
            self.logger.debug(f"YOLO batch: {batch_paths}")
            results = self.yolo_model(batch_paths)
            for r in results:
                objects = []
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = self.yolo_model.names.get(cls_id, str(cls_id))
                    confidence = float(box.conf[0])
                    if confidence > 0.3:
                        objects.append({
                            "class": cls_name,
                            "confidence": confidence,
                            "bbox": [float(x) for x in box.xyxy[0]]
                        })
                all_objects.append(objects)
        self.logger.info(f"YOLO batch inference finished. Total objects: {sum(len(o) for o in all_objects)}")
        return all_objects if isinstance(all_objects, list) else []

    def _extract_blip_caption_batch(self, image_paths) -> list:
        self.logger.info(f"Running BLIP batch captioning on {len(image_paths)} images.")
        captions = []
        for i in range(0, len(image_paths), self.multimodal_batch_size):
            batch_paths = image_paths[i:i+self.multimodal_batch_size]
            self.logger.debug(f"BLIP batch: {batch_paths}")
            images = [Image.open(p).convert("RGB") for p in batch_paths]
            inputs = self.blip_processor(images, return_tensors="pt", padding=True)
            device_inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self.blip_model.generate(**device_inputs, max_new_tokens=50)
                batch_captions = [self.blip_processor.decode(o, skip_special_tokens=True) for o in outputs]
            captions.extend(batch_captions)
        self.logger.info(f"BLIP batch captioning finished. Total captions: {len(captions)}")
        return captions if isinstance(captions, list) else []

    def _extract_clip_embedding_batch(self, image_paths) -> list:
        self.logger.info(f"Running CLIP batch embedding on {len(image_paths)} images.")
        all_embeddings = []
        for i in range(0, len(image_paths), self.multimodal_batch_size):
            batch_paths = image_paths[i:i+self.multimodal_batch_size]
            self.logger.debug(f"CLIP batch: {batch_paths}")
            images = [self.clip_preprocess(Image.open(p).convert('RGB')) for p in batch_paths]
            images = torch.stack(images).to(self.device)
            with torch.no_grad():
                embeddings = self.clip_model.encode_image(images)
            all_embeddings.extend(embeddings.cpu().numpy())
        self.logger.info(f"CLIP batch embedding finished. Total embeddings: {len(all_embeddings)}")
        return all_embeddings if isinstance(all_embeddings, list) else []

    def _extract_yolo_features(self, image_path) -> list:
        return self._extract_yolo_features_batch([image_path])[0] if self._extract_yolo_features_batch([image_path]) else []
    def _extract_blip_caption(self, image_path) -> str:
        return self._extract_blip_caption_batch([image_path])[0] if self._extract_blip_caption_batch([image_path]) else ""
    def _extract_clip_embedding(self, image_path) -> list:
        return self._extract_clip_embedding_batch([image_path])[0] if self._extract_clip_embedding_batch([image_path]) else []

    def _analyze_with_gpt4o_enhanced(self, image_path, yolo_objects, blip_caption, ocr_text, audio_text) -> dict:
        """Analyze image using GPT4O with comprehensive context"""
        if self.gpt4o_config is None:
            logger.debug("DEBUG: GPT4O config is None, fallback.")
            return self._create_fallback_result(image_path, ocr_text, audio_text)
        
        try:
            # Build context from all available information
            context_parts = []
            if blip_caption:
                context_parts.append(f"BLIP caption: {blip_caption}")
            if yolo_objects:
                context_parts.append(f"YOLO objects: {', '.join([obj['class'] for obj in yolo_objects[:3]])}")
            if ocr_text:
                context_parts.append(f"Text in image: {ocr_text}")
            if audio_text:
                context_parts.append(f"Audio transcription: {audio_text}")
            
            context = " | ".join(context_parts) if context_parts else ""
            
            # Get prompt from config
            prompt = self.gpt4o_config.get('prompt', 
                "Analyze this TikTok video frame and provide a detailed description of what you see. Focus on products, people, actions, and any text visible in the image. Return a JSON response with the following structure: {\"description\": \"detailed visual description\", \"primary_category\": \"main product category\", \"secondary_category\": \"sub-category\", \"tertiary_category\": \"specific product type\", \"confidence\": 0.95}")
            
            # Add context to prompt if available
            if context:
                prompt = f"{prompt}\n\nAdditional context: {context}"
            
            # Log the prompt for monitoring
            self.logger.info("=" * 80)
            self.logger.info("GPT4O PROMPT MONITORING")
            self.logger.info("=" * 80)
            self.logger.info(f"Image: {os.path.basename(image_path)}")
            self.logger.info(f"Prompt length: {len(prompt)} characters")
            self.logger.info("Prompt content:")
            self.logger.info("-" * 40)
            self.logger.info(prompt)
            self.logger.info("-" * 40)
            
            # Prepare content for GPT4O API
            content = []
            content.append({"type": "text", "text": prompt})
            
            # Compress image to reduce token consumption (replaces original file)
            if os.path.exists(image_path):
                try:
                    # Compress the image (replaces original)
                    self.image_compressor.compress_image(image_path)
                    
                    # Use the same image path (now compressed) for API
                    data_url = image_to_data_url(image_path)
                    content.append({"type": "image_url", "image_url": {"url": data_url}})
                except Exception as e:
                    logger.error(f"Could not compress or load image for GPT4O: {e}")
                    return self._create_fallback_result(image_path, ocr_text, audio_text)
            
            # Call GPT4O API
            self.logger.info(f"Sending request to GPT4O for image: {image_path}")
            response = openai.chat.completions.create(
                model=self.gpt4o_config.get('model_name', 'gpt-4o-mini'),
                messages=[{"role": "user", "content": content}],
                max_tokens=self.gpt4o_config.get('max_tokens', 2048),
                temperature=self.gpt4o_config.get('temperature', 0.1),
            )
            
            answer = response.choices[0].message.content or ""
            self.logger.info(f"GPT4O response received: {len(answer)} characters")
            
            usage = getattr(response, "usage", None)
            if usage is not None:
                prompt_tokens = getattr(usage, "prompt_tokens", 0)
                completion_tokens = getattr(usage, "completion_tokens", 0)
                total_tokens = getattr(usage, "total_tokens", 0)
                from .shared_models import load_config
                current_config = load_config()
                price = calc_gpt4o_price(prompt_tokens, completion_tokens, current_config)
                self.logger.info(f"GPT4O token usage: prompt={prompt_tokens}, completion={completion_tokens}, total={total_tokens}, cost=${price:.6f}")
            
            # Parse response
            result = self._parse_gpt4o_response(answer)
            return result if isinstance(result, dict) else {}
            
        except Exception as e:
            logger.error(f"ERROR in enhanced GPT4O analysis: {e}")
            return self._create_fallback_result(image_path, ocr_text, audio_text)

    def _parse_gpt4o_response(self, response) -> dict:
        """Parse GPT4O response with improved JSON extraction."""
        try:
            # First try to extract JSON from code blocks
            code_block_match = re.search(r'```(?:json)?\s*(\{[\s\S]*?\})\s*```', response, re.DOTALL)
            if code_block_match:
                json_str = code_block_match.group(1)
            else:
                # Fallback to original method - extract JSON content wrapped in braces
                match = re.search(r'\{[\s\S]*?\}', response)
                if match:
                    json_str = match.group(0)
                else:
                    logger.warning("Warning: No JSON found in response, using text extraction")
                    return self._extract_info_from_text(response)
            
            # Clean JSON string
            json_str = re.sub(r'[\n\r\t]', ' ', json_str)
            json_str = re.sub(r'\s+', ' ', json_str)
            # Parse JSON
            result = json.loads(json_str)
            
            # Ensure all required fields are present with default values
            default_fields = {
                'video_description': 'No description available',
                'primary_category': 'Unknown',
                'secondary_category': 'Unknown',
                'tertiary_category': 'Unknown',
                'commercial_intent': 'unknown',
                'product_placement': 'unknown',
                'key_products': [],
                'brands_mentioned': [],
                'content_creative_ideas': 'Unknown',
                'emotional_value': 'Unknown',
                'selling_points': [],
                'user_demographics': 'Unknown',
                'user_preferences': 'Unknown',
                'user_pain_points': 'Unknown',
                'user_goals': 'Unknown',
                'compliance_issues': [],
                'engagement_potential': 'unknown',
                'trend_alignment': []
            }
            
            # Set default values for missing fields
            for field, default_value in default_fields.items():
                if field not in result:
                    result[field] = default_value
            
            # Handle nested JSON structures
            if 'optimization_suggestions' not in result:
                result['optimization_suggestions'] = {
                    'content': [],
                    'product_placement': [],
                    'content_creative_ideas': [],
                    'emotional_value': [],
                    'compliance_issues': []
                }
            else:
                # Ensure all optimization_suggestions fields exist
                opt_fields = {
                    'content': [],
                    'product_placement': [],
                    'content_creative_ideas': [],
                    'emotional_value': [],
                    'compliance_issues': []
                }
                for field, default_value in opt_fields.items():
                    if field not in result['optimization_suggestions']:
                        result['optimization_suggestions'][field] = default_value
            
            # Check for placeholder text and try to extract meaningful content
            placeholder_detected = False
            
            if 'detailed description of what you see' in result['video_description'] or 'detailed visual description' in result['video_description']:
                logger.warning("Warning: Detected placeholder text in video_description")
                placeholder_detected = True
                # Try to extract actual description from the response
                result['video_description'] = self._extract_actual_description(response)
            
            if 'specific primary category' in result['primary_category'] or 'your specific primary category' in result['primary_category']:
                logger.warning("Warning: Detected placeholder text in primary_category")
                placeholder_detected = True
                result['primary_category'] = self._extract_actual_category(response, 'primary')
            
            if 'specific secondary category' in result['secondary_category'] or 'your specific secondary category' in result['secondary_category']:
                logger.warning("Warning: Detected placeholder text in secondary_category")
                placeholder_detected = True
                result['secondary_category'] = self._extract_actual_category(response, 'secondary')
            
            if 'specific tertiary category' in result['tertiary_category'] or 'your specific tertiary category' in result['tertiary_category']:
                logger.warning("Warning: Detected placeholder text in tertiary_category")
                placeholder_detected = True
                result['tertiary_category'] = self._extract_actual_category(response, 'tertiary')
            
            if placeholder_detected:
                logger.debug("Attempting to extract actual content from GPT4O response...")
            
            # Validate and clean results - return all fields
            if not isinstance(result, dict):
                logger.error(f"Parsed GPT4O response is not a dict: {type(result)}: {result}")
                return self._extract_info_from_text(response)
            return result
                
        except Exception as e:
            logger.error(f"Error parsing GPT4O response: {e}")
            logger.debug(f"Response was: {response[:200]}...")
            return self._extract_info_from_text(response)

    def _extract_actual_description(self, response) -> str:
        """Extract actual description from GPT4O response."""
        try:
            # Look for video_description in the response text
            lines = response.split('\n')
            for line in lines:
                if '"video_description"' in line and ':' in line:
                    # Extract content between quotes
                    start = line.find('"video_description"') + len('"video_description"')
                    content = line[start:].strip()
                    if content.startswith(':'):
                        content = content[1:].strip()
                    if content.startswith('"'):
                        content = content[1:]
                    if content.endswith('"'):
                        content = content[:-1]
                    if content and not 'detailed description of what you see' in content:
                        return content
            
            # Fallback: look for any meaningful text
            for line in lines:
                if ':' in line and len(line) > 20 and not line.startswith('"'):
                    return line.strip()
            
            return "Image analysis completed"
        except:
            return "Image analysis completed"

    def _extract_actual_category(self, response, category_type) -> str:
        """Extract actual category from Qwen response."""
        try:
            lines = response.split('\n')
            for line in lines:
                if f'"{category_type}_category"' in line and ':' in line:
                    # Extract content between quotes
                    start = line.find(f'"{category_type}_category"') + len(f'"{category_type}_category"')
                    content = line[start:].strip()
                    if content.startswith(':'):
                        content = content[1:].strip()
                    if content.startswith('"'):
                        content = content[1:]
                    if content.endswith('"'):
                        content = content[:-1]
                    if content and not 'specific' in content.lower():
                        return content
            
            return "Unknown"
        except:
            return "Unknown"

    def _extract_info_from_text(self, text) -> dict:
        """Extract information from text when JSON parsing fails."""
        # Simple text parsing as fallback
        lines = text.split('\n')
        description = ""
        primary = "Unknown"
        secondary = "Unknown"
        tertiary = "Unknown"
        
        for line in lines:
            line_lower = line.lower()
            if 'description' in line_lower and ':' in line:
                description = line.split(':', 1)[1].strip().strip('"')
            elif 'primary' in line_lower and 'category' in line_lower and ':' in line:
                primary = line.split(':', 1)[1].strip().strip('"')
            elif 'secondary' in line_lower and 'category' in line_lower and ':' in line:
                secondary = line.split(':', 1)[1].strip().strip('"')
            elif 'tertiary' in line_lower and 'category' in line_lower and ':' in line:
                tertiary = line.split(':', 1)[1].strip().strip('"')
        
        if not description:
            description = text[:200] + "..." if len(text) > 200 else text
        
        return {
            'video_description': description,
            'primary_category': primary,
            'secondary_category': secondary,
            'tertiary_category': tertiary,
            'content_type': 'other',
            'target_audience': 'general',
            'audio_relevance': 'unknown',
            'audio_summary': 'none',
            # Add new fields with default values
            'commercial_intent': 'unknown',
            'product_placement': 'unknown',
            'key_products': [],
            'brands_mentioned': [],
            'content_creative_ideas': 'Unknown',
            'emotional_value': 'Unknown',
            'selling_points': [],
            'user_demographics': 'Unknown',
            'user_preferences': 'Unknown',
            'user_pain_points': 'Unknown',
            'user_goals': 'Unknown',
            'compliance_issues': [],
            'engagement_potential': 'unknown',
            'trend_alignment': [],
            'optimization_suggestions': {
                'content': [],
                'product_placement': [],
                'content_creative_ideas': [],
                'emotional_value': [],
                'compliance_issues': []
            }
        } if isinstance(description, str) else {}

    def _create_fallback_result(self, image_path, ocr_text, audio_text) -> dict:
        """Create fallback result when Qwen is not available."""
        try:
            # Use BLIP and YOLO for fallback
            if not os.path.exists(image_path): logger.warning(f"Warning: file does not exist: {image_path}"); return {}
            blip_caption = self._extract_blip_caption(image_path)
            yolo_objects = self._extract_yolo_features(image_path)
            
            description_parts = []
            if blip_caption:
                description_parts.append(f"BLIP: {blip_caption}")
            
            if yolo_objects:
                objects = [obj['class'] for obj in yolo_objects[:3]]
                description_parts.append(f"Objects: {', '.join(objects)}")
            
            if ocr_text:
                description_parts.append(f"OCR: {ocr_text}")
            
            if audio_text:
                description_parts.append(f"Audio: {audio_text}")
            
            description = " | ".join(description_parts) if description_parts else "No description available"
            
            # Simple categorization based on content
            primary, secondary, tertiary = self._simple_categorization(description, yolo_objects)
            
            return {
                'video_description': description,
                'primary_category': primary,
                'secondary_category': secondary,
                'tertiary_category': tertiary,
                'content_type': 'other',
                'target_audience': 'general',
                'audio_relevance': 'unknown',
                'audio_summary': 'none'
            } if isinstance(description, str) else {}
            
        except Exception as e:
            logger.error(f"Error in fallback result creation: {e}")
            return {
                'video_description': 'Analysis failed',
                'primary_category': 'Unknown',
                'secondary_category': 'Unknown',
                'tertiary_category': 'Unknown',
                'content_type': 'other',
                'target_audience': 'general',
                'audio_relevance': 'unknown',
                'audio_summary': 'none'
            }

    def _simple_categorization(self, description, yolo_objects) -> tuple:
        """Simple categorization based on keywords and detected objects."""
        description_lower = description.lower()
        object_classes = [obj['class'].lower() for obj in yolo_objects]
        
        # Enhanced keyword matching with more specific categories
        categories = {
            'Beauty and Personal Care': {
                'keywords': ['makeup', 'cosmetic', 'lipstick', 'foundation', 'skincare', 'beauty', 'perfume', 'shampoo'],
                'secondary': 'Makeup',
                'tertiary': 'Foundation'
            },
            'Fashion': {
                'keywords': ['clothing', 'dress', 'shirt', 'pants', 'shoes', 'jewelry', 'accessory', 'bag', 'watch', 'top', 'jeans', 'black'],
                'secondary': 'Clothing',
                'tertiary': 'Dresses'
            },
            'Electronics': {
                'keywords': ['phone', 'laptop', 'computer', 'camera', 'tv', 'electronic', 'device'],
                'secondary': 'Mobile Devices',
                'tertiary': 'Smartphones'
            },
            'Food and Beverages': {
                'keywords': ['food', 'drink', 'snack', 'beverage', 'meal', 'grocery', 'store', 'aisle'],
                'secondary': 'Snacks',
                'tertiary': 'Other'
            },
            'Home and Garden': {
                'keywords': ['furniture', 'home', 'kitchen', 'appliance', 'decoration', 'shelves', 'boxes'],
                'secondary': 'Furniture',
                'tertiary': 'Other'
            }
        }
        
        # Check each category with scoring
        best_score = 0
        best_category = ('Other', 'Other', 'Other')
        
        for primary, info in categories.items():
            score = 0
            # Check description keywords
            for keyword in info['keywords']:
                if keyword in description_lower:
                    score += 1
            
            # Check detected objects
            for keyword in info['keywords']:
                if keyword in object_classes:
                    score += 2  # Objects get higher weight
            
            if score > best_score:
                best_score = score
                best_category = (primary, info['secondary'], info['tertiary'])
        
        return best_category if isinstance(best_category, tuple) else ("Other", "Other", "Other")

    def extract_gpt4o_features(self, frames, video_name, audio_transcript="") -> dict:
        if not frames:
            return {}
        result = {
            "video_description": "",
            "primary_category": "",
            "secondary_category": "",
            "tertiary_category": "",
            "commercial_intent": "",
            "product_placement": "",
            "key_products": [],
            "brands_mentioned": [],
            "content_creative_ideas": "",
            "emotional_value": "",
            "selling_points": [],
            "user_demographics": "",
            "user_preferences": "",
            "user_pain_points": "",
            "user_goals": "",
            "compliance_issues": [],
            "engagement_potential": "",
            "trend_alignment": [],
            "optimization_suggestions": {
                "content": [],
                "product_placement": [],
                "content_creative_ideas": [],
                "emotional_value": [],
                "compliance_issues": []
            }
        }
        return result if isinstance(result, dict) else {}

    def _analyze_video_frames_batch(self, frame_files, video_name=None, audio_transcript="") -> dict:
        if not frame_files:
            return {
                'video_description': '',
                'primary_category': 'Unknown',
                'secondary_category': 'Unknown',
                'tertiary_category': 'Unknown'
            }
        
        try:
            max_frames = 5
            if len(frame_files) > max_frames:
                step = len(frame_files) // max_frames
                selected_frames = [frame_files[i] for i in range(0, len(frame_files), step)][:max_frames]
                self.logger.info(f"Selected {len(selected_frames)} frames from {len(frame_files)} total frames for batch analysis")
            else:
                selected_frames = frame_files
            
            # Compress images to reduce token consumption (replaces original files)
            self.logger.info("Compressing images to optimize token usage...")
            self.image_compressor.compress_images_batch(selected_frames)
            
            # Use the same frames (now compressed) for analysis
            yolo_objects_batch = self._extract_yolo_features_batch(selected_frames)
            blip_captions_batch = self._extract_blip_caption_batch(selected_frames)
            
            prompt = self._build_batch_analysis_prompt(selected_frames, yolo_objects_batch, blip_captions_batch, audio_transcript)
            
            content = [{"type": "text", "text": prompt}]
            
            # Use compressed images for GPT4O API
            for frame_path in selected_frames:
                try:
                    data_url = image_to_data_url(frame_path)
                    content.append({"type": "image_url", "image_url": {"url": data_url}})
                except Exception as e:
                    self.logger.warning(f"Failed to add compressed image {frame_path}: {e}")
            
            response = self._call_gpt4o_api(content)
            
            if response:
                analysis_result = self._parse_batch_gpt4o_response(response, selected_frames, video_name, audio_transcript)
                
                if video_name:
                    self._save_batch_analysis_results(analysis_result, frame_files[0].rsplit('/', 1)[0], video_name)
                
                return analysis_result if isinstance(analysis_result, dict) else {}
            else:
                self.logger.warning("Batch GPT4O analysis failed, falling back to frame-by-frame analysis")
                return self._fallback_frame_by_frame_analysis(frame_files, video_name, audio_transcript)
                
        except Exception as e:
            self.logger.error(f"Error in batch frame analysis: {e}")
            return self._fallback_frame_by_frame_analysis(frame_files, video_name, audio_transcript)

    def _build_batch_analysis_prompt(self, frame_files, yolo_objects_batch, blip_captions_batch, audio_transcript) -> str:
        # Use the comprehensive prompt from config
        batch_prompt = self.gpt4o_config.get('prompt', 
            """You are a professional TikTok video content analysis expert. 
        Please analyze the following video keyframes and provide comprehensive content analysis.

        Please carefully observe all frames and analyze based on the following information:
        1. Visual content of each frame
        2. Detected objects and products
        3. Audio transcription content (if available)
        4. Coherence and storytelling between frames

        Please return a JSON format response with the following structure:
        {{
            "video_description": "comprehensive description of the entire video",
            "primary_category": "main product category",
            "secondary_category": "secondary product category", 
            "tertiary_category": "specific product type",
            "commercial_intent": "commercial/non-commercial/educational",
            "product_placement": "explicit/subtle/none",
            "key_products": ["product1", "product2", ...],
            "brands_mentioned": ["brand1", "brand2", ...],
            "content_creative_ideas": "content creative approach (Before/After, Tutorial, Review, etc.)",
            "emotional_value": "emotional appeal (confidence, beauty, empowerment, etc.)",
            "selling_points": ["key selling points like long-wear, oil-control, time-saving, eco-friendly, etc."],
            "user_demographics": "specific target user group (age, gender, lifestyle, etc. )",
            "user_preferences": "specific target user preferences (color, size, etc. )",
            "user_pain_points": "specific target user pain points (skin type, skin concerns, etc. )",
            "user_goals": "specific target user goals (skin care, makeup, etc. )",
            "compliance_issues": ["issue1", "issue2", ...],
            "engagement_potential": "high/medium/low",
            "trend_alignment": ["current_trend1", "current_trend2", ...],
            "optimization_suggestions": {{
                "content": ["suggestion1", "suggestion2", ...],
                "product_placement": ["suggestion1", "suggestion2", ...],
                "content_creative_ideas": ["suggestion1", "suggestion2", ...],
                "emotional_value": ["suggestion1", "suggestion2", ...],
                "compliance_issues": ["suggestion1", "suggestion2", ...],
            }}
        }}

        Analysis requirements:
        - Focus on commercial intent and product showcase
        - Identify main product categories and brands
        - Analyze target audience demographics and preferences
        - Evaluate commercial value of content
        - Identify content creative approach (Before/After, Tutorial, etc.)
        - Analyze emotional value and appeal
        - Extract key selling points and product benefits
        - Provide brief analysis for each frame
        - Compliance considers 25 items total, such as:
            - Auctions: Flags content promoting bidding or auction-based sales models.
            - Exaggerated promises: Detects unrealistic claims such as "instant results" or "guaranteed outcomes."
            - False or misleading info: Identifies fake reviews, unverified claims, or inconsistent product messaging.
            - Gambling & gamification: Flags lottery, prize wheels, or game-like mechanics that simulate gambling.
            - Illegal or criminal activity: Detects promotion of counterfeits, unlicensed products, or criminal behavior.
        - Analyze user journey and conversion funnel
        - Identify content effectiveness indicators
        - Evaluate brand safety and compliance risks
        - Assess competitive positioning
        Audio transcription content: {audio_transcript}

        Frames:""")
        
        prompt = batch_prompt.format(audio_transcript=audio_transcript)

        # Add frame information to prompt
        for i, (frame_path, yolo_objects, blip_caption) in enumerate(zip(frame_files, yolo_objects_batch, blip_captions_batch)):
            frame_name = os.path.basename(frame_path)
            objects_str = ", ".join([obj['class'] for obj in yolo_objects[:5]]) if yolo_objects else "No objects detected"
            prompt += f"\n\nFrame {i+1} ({frame_name}):"
            prompt += f"\n- BLIP description: {blip_caption}"
            prompt += f"\n- Detected objects: {objects_str}"
        
        # Log the batch prompt for monitoring
        self.logger.info("=" * 80)
        self.logger.info("GPT4O BATCH PROMPT MONITORING")
        self.logger.info("=" * 80)
        self.logger.info(f"Number of frames: {len(frame_files)}")
        self.logger.info(f"Prompt length: {len(prompt)} characters")
        self.logger.info("Prompt content:")
        self.logger.info("-" * 40)
        self.logger.info(prompt)
        self.logger.info("-" * 40)
        
        return prompt if isinstance(prompt, str) else ""

    def _call_gpt4o_api(self, content) -> str:
        if self.gpt4o_config is None:
            return ""
        
        try:
            from .shared_models import load_config
            current_config = load_config()
            current_gpt4o_config = current_config.get('models', {}).get('gpt4o', {})
            
            response = openai.chat.completions.create(
                model=current_gpt4o_config.get('model_name', 'gpt-4o-mini'),
                messages=[{"role": "user", "content": content}],
                max_tokens=current_gpt4o_config.get('max_tokens', 2048),
                temperature=current_gpt4o_config.get('temperature', 0.1)
            )
            prompt_tokens = response.usage.prompt_tokens
            completion_tokens = response.usage.completion_tokens
            cost = calc_gpt4o_price(prompt_tokens, completion_tokens, current_config)
            self.logger.info(f"GPT4O API call completed - input tokens: {prompt_tokens}, output tokens: {completion_tokens}, cost: ${cost:.4f}")
            
            return response.choices[0].message.content if hasattr(response, 'choices') and response.choices else ""
            
        except Exception as e:
            self.logger.error(f"GPT4O API Failed: {e}")
            return ""

    def _parse_batch_gpt4o_response(self, response, frame_files, video_name, audio_transcript) -> dict:
        try:
            import re
            
            # First try to extract JSON from code blocks
            code_block_match = re.search(r'```(?:json)?\s*(\{[\s\S]*?\})\s*```', response, re.DOTALL)
            if code_block_match:
                json_str = code_block_match.group(1)
            else:
                # Fallback to original method - extract JSON content wrapped in braces
                json_match = re.search(r'\{[\s\S]*?\}', response, re.DOTALL)
                if json_match:
                    json_str = json_match.group()
                else:
                    self.logger.warning("No JSON found in response, using text extraction")
                    return self._extract_info_from_text(response)
            
            # Clean JSON string - be more careful with cleaning
            json_str = json_str.strip()
            # Remove any trailing commas before closing braces/brackets
            json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)
            # Fix common JSON formatting issues
            json_str = re.sub(r'(["\w])\s*,\s*(["\w])', r'\1, \2', json_str)
            
            self.logger.info(f"Cleaned JSON string: {json_str[:300]}...")
            
            try:
                result = json.loads(json_str)
            except json.JSONDecodeError as e:
                self.logger.warning(f"JSON decode error: {e}")
                self.logger.warning(f"Attempting to fix JSON: {json_str[:500]}...")
                
                # Try to fix common JSON issues
                # Remove trailing commas
                json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)
                # Fix unescaped quotes in strings
                json_str = re.sub(r'([^\\])"([^"]*)"([^\\])', r'\1"\2"\3', json_str)
                
                try:
                    result = json.loads(json_str)
                except json.JSONDecodeError:
                    self.logger.error("Failed to parse JSON even after cleaning")
                    return self._extract_info_from_text(response)
            
            # Ensure all required fields are present with default values
            default_fields = {
                'video_description': 'No description available',
                'primary_category': 'Unknown',
                'secondary_category': 'Unknown',
                'tertiary_category': 'Unknown',
                'commercial_intent': 'unknown',
                'product_placement': 'unknown',
                'key_products': [],
                'brands_mentioned': [],
                'content_creative_ideas': 'Unknown',
                'emotional_value': 'Unknown',
                'selling_points': [],
                'user_demographics': 'Unknown',
                'user_preferences': 'Unknown',
                'user_pain_points': 'Unknown',
                'user_goals': 'Unknown',
                'compliance_issues': [],
                'engagement_potential': 'unknown',
                'trend_alignment': []
            }
            
            # Set default values for missing fields
            for field, default_value in default_fields.items():
                if field not in result:
                    result[field] = default_value
            
            # Handle nested JSON structures
            if 'optimization_suggestions' not in result:
                result['optimization_suggestions'] = {
                    'content': [],
                    'product_placement': [],
                    'content_creative_ideas': [],
                    'emotional_value': [],
                    'compliance_issues': []
                }
            else:
                # Ensure all optimization_suggestions fields exist
                opt_fields = {
                    'content': [],
                    'product_placement': [],
                    'content_creative_ideas': [],
                    'emotional_value': [],
                    'compliance_issues': []
                }
                for field, default_value in opt_fields.items():
                    if field not in result['optimization_suggestions']:
                        result['optimization_suggestions'][field] = default_value
            
            return result
                
        except Exception as e:
            self.logger.error(f"Failed to parse batch GPT4O response: {e}")
            self.logger.error(f"Response was: {response[:500]}...")
            return self._extract_info_from_text(response)

    def _save_batch_analysis_results(self, analysis_result, frame_dir, video_name) -> None:
        try:
            json_filename = f"{video_name}_batch_gpt4o_analysis.json"
            json_path = os.path.join(frame_dir, json_filename)
            
            json_data = {
                "video_name": video_name,
                "analysis_timestamp": timezone.now().isoformat(),
                "analysis_type": "batch_gpt4o",
                "audio_transcript": analysis_result.get('audio_transcript', ''),
                "analysis_result": analysis_result
            }
            
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Batch GPT4O analysis results saved to: {json_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to save batch analysis results: {e}")

    def _fallback_frame_by_frame_analysis(self, frame_files, video_name, audio_transcript) -> dict:
        self.logger.info("Using frame-by-frame analysis as fallback")
        ocr_texts = ["" for _ in frame_files]
        audio_texts = [audio_transcript for _ in frame_files]
        batch_results = self.extract_comprehensive_features_batch(frame_files, ocr_texts, audio_texts)
        
        results = []
        for i, analysis in enumerate(batch_results):
            results.append({
                "frame": os.path.basename(frame_files[i]),
                "frame_path": frame_files[i],
                "video_description": analysis['video_description'],
                "primary_category": analysis['primary_category'],
                "secondary_category": analysis['secondary_category'],
                "tertiary_category": analysis['tertiary_category'],
                "content_type": analysis['content_type'],
                "target_audience": analysis['target_audience'],
                "audio_relevance": analysis.get('audio_relevance', 'unknown'),
                "audio_summary": analysis.get('audio_summary', 'none'),
                "ocr_text": ocr_texts[i],
                # Add new fields with default values
                "commercial_intent": "unknown",
                "product_placement": "unknown",
                "key_products": [],
                "brands_mentioned": [],
                "content_creative_ideas": "Unknown",
                "emotional_value": "Unknown",
                "selling_points": [],
                "user_demographics": "Unknown",
                "user_preferences": "Unknown",
                "user_pain_points": "Unknown",
                "user_goals": "Unknown",
                "compliance_issues": [],
                "engagement_potential": "unknown",
                "trend_alignment": [],
                "optimization_suggestions": {
                    "content": [],
                    "product_placement": [],
                    "content_creative_ideas": [],
                    "emotional_value": [],
                    "compliance_issues": []
                }
            })
        
        if results and video_name:
            try:
                json_filename = f"{video_name}_fallback_gpt4o_analysis.json"
                json_path = os.path.join(frame_files[0].rsplit('/', 1)[0], json_filename)
                
                json_data = {
                    "video_name": video_name,
                    "analysis_timestamp": timezone.now().isoformat(),
                    "analysis_type": "fallback_frame_by_frame",
                    "total_frames_analyzed": len(results),
                    "audio_transcript": audio_transcript,
                    "frame_analyses": results,
                    "summary": {
                        "video_description": " | ".join([r['video_description'] for r in results[:3]]),
                        "primary_category": self._get_most_common_category(results, 'primary_category'),
                        "secondary_category": self._get_most_common_category(results, 'secondary_category'),
                        "tertiary_category": self._get_most_common_category(results, 'tertiary_category'),
                        "commercial_intent": "unknown",
                        "product_placement": "unknown",
                        "key_products": [],
                        "brands_mentioned": [],
                        "content_creative_ideas": "Unknown",
                        "emotional_value": "Unknown",
                        "selling_points": [],
                        "user_demographics": "Unknown",
                        "user_preferences": "Unknown",
                        "user_pain_points": "Unknown",
                        "user_goals": "Unknown",
                        "compliance_issues": [],
                        "engagement_potential": "unknown",
                        "trend_alignment": [],
                        "optimization_suggestions": {
                            "content": [],
                            "product_placement": [],
                            "content_creative_ideas": [],
                            "emotional_value": [],
                            "compliance_issues": []
                        }
                    }
                }
                
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(json_data, f, indent=2, ensure_ascii=False)
                
                self.logger.info(f"Fallback analysis results saved to: {json_path}")
                
            except Exception as e:
                self.logger.error(f"Failed to save fallback analysis results: {e}")
        
        if not results:
            return {
                'video_description': '',
                'primary_category': 'Unknown',
                'secondary_category': 'Unknown',
                'tertiary_category': 'Unknown',
                'commercial_intent': 'unknown',
                'product_placement': 'unknown',
                'key_products': [],
                'brands_mentioned': [],
                'content_creative_ideas': 'Unknown',
                'emotional_value': 'Unknown',
                'selling_points': [],
                'user_demographics': 'Unknown',
                'user_preferences': 'Unknown',
                'user_pain_points': 'Unknown',
                'user_goals': 'Unknown',
                'compliance_issues': [],
                'engagement_potential': 'unknown',
                'trend_alignment': [],
                'optimization_suggestions': {
                    'content': [],
                    'product_placement': [],
                    'content_creative_ideas': [],
                    'emotional_value': [],
                    'compliance_issues': []
                }
            }
        
        descriptions = [r['video_description'] for r in results]
        categories = {}
        for result in results:
            for key in ['primary_category', 'secondary_category', 'tertiary_category']:
                if key not in categories:
                    categories[key] = {}
                cat = result[key]
                categories[key][cat] = categories[key].get(cat, 0) + 1
        
        most_common = {}
        for key in categories:
            most_common[key] = max(categories[key].items(), key=lambda x: x[1])[0]
        
        summary_description = " | ".join(descriptions[:3])
        return {
            'video_description': summary_description,
            'primary_category': most_common['primary_category'],
            'secondary_category': most_common['secondary_category'],
            'tertiary_category': most_common['tertiary_category'],
            'commercial_intent': 'unknown',
            'product_placement': 'unknown',
            'key_products': [],
            'brands_mentioned': [],
            'content_creative_ideas': 'Unknown',
            'emotional_value': 'Unknown',
            'selling_points': [],
            'user_demographics': 'Unknown',
            'user_preferences': 'Unknown',
            'user_pain_points': 'Unknown',
            'user_goals': 'Unknown',
            'compliance_issues': [],
            'engagement_potential': 'unknown',
            'trend_alignment': [],
            'optimization_suggestions': {
                'content': [],
                'product_placement': [],
                'content_creative_ideas': [],
                'emotional_value': [],
                'compliance_issues': []
            }
        } if isinstance(summary_description, str) else {}

    def generate_video_summary_csv(self, gpt4o_results, output_path) -> object:
        """Generate CSV with video description and AI categorization"""
        if not gpt4o_results:
            return None
        
        # Aggregate results
        descriptions = []
        primary_categories = {}
        secondary_categories = {}
        tertiary_categories = {}
        
        for result in gpt4o_results:
            descriptions.append(result['description'])
            
            # Count categories
            primary = result['primary_category']
            secondary = result['secondary_category']
            tertiary = result['tertiary_category']
            
            primary_categories[primary] = primary_categories.get(primary, 0) + 1
            secondary_categories[secondary] = secondary_categories.get(secondary, 0) + 1
            tertiary_categories[tertiary] = tertiary_categories.get(tertiary, 0) + 1
        
        # Get most common categories
        most_common_primary = max(primary_categories.items(), key=lambda x: x[1])[0] if primary_categories else "Unknown"
        most_common_secondary = max(secondary_categories.items(), key=lambda x: x[1])[0] if secondary_categories else "Unknown"
        most_common_tertiary = max(tertiary_categories.items(), key=lambda x: x[1])[0] if tertiary_categories else "Unknown"
        
        # Create summary description
        summary_description = " | ".join(descriptions[:3])  # Take first 3 descriptions
        
        # Create DataFrame
        df = pd.DataFrame([{
            'Video_Name': gpt4o_results[0]['frame'].split('_representative_')[0] if gpt4o_results else "Unknown",
            'Description_of_Video': summary_description,
            'Primary_Category': most_common_primary,
            'Secondary_Category': most_common_secondary,
            'Tertiary_Category': most_common_tertiary,
            'Category_Confidence_Primary': primary_categories.get(most_common_primary, 0) / len(gpt4o_results),
            'Category_Confidence_Secondary': secondary_categories.get(most_common_secondary, 0) / len(gpt4o_results),
            'Category_Confidence_Tertiary': tertiary_categories.get(most_common_tertiary, 0) / len(gpt4o_results)
        }])
        
        # Save to CSV
        df.to_csv(output_path, index=False)
        logger.info(f"Video summary saved to: {output_path}")
        
        return df if hasattr(df, 'to_csv') else None
        
    def _get_most_common_category(self, results, category_key) -> str:
        """Helper method to get the most common category from results."""
        categories = {}
        for result in results:
            cat = result.get(category_key, 'Unknown')
            categories[cat] = categories.get(cat, 0) + 1
        
        if not categories:
            return 'Unknown'
        
        return max(categories.items(), key=lambda x: x[1])[0] 