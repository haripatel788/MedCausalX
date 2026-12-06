"""
Qwen2.5-VL Model Wrapper for MedCausalX.
Provides unified interface for vision-language processing.
"""

import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from typing import Dict, List, Optional, Union
from PIL import Image
import numpy as np


class QwenVLWrapper:
    """
    Wrapper for Qwen2.5-VL model operations.

    Handles:
        - Image preprocessing
        - Multi-modal input processing
        - Generation with medical constraints
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-32B-Instruct",
        device_map: str = "auto",
        torch_dtype: torch.dtype = torch.bfloat16,
        trust_remote_code: bool = True
    ):
        """
        Initialize Qwen VL model.

        Args:
            model_name: Pretrained model identifier
            device_map: Device allocation strategy
            torch_dtype: Compute precision
            trust_remote_code: Enable custom modeling code
        """
        self.model_name = model_name
        self.device_map = device_map

        # Load processor
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code
        )

        # Set padding token if not exists
        if self.processor.tokenizer.pad_token is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

    def preprocess_image(
        self,
        image: Union[str, Image.Image, np.ndarray]
    ) -> Image.Image:
        """
        Preprocess image for model input.

        Args:
            image: Image path, PIL Image, or numpy array

        Returns:
            Preprocessed PIL Image
        """
        if isinstance(image, str):
            image = Image.open(image)
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        # Convert to RGB
        if image.mode != "RGB":
            image = image.convert("RGB")

        return image

    def prepare_inputs(
        self,
        images: Union[Image.Image, List[Image.Image]],
        texts: Union[str, List[str]],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 2048
    ) -> Dict[str, torch.Tensor]:
        """
        Prepare multi-modal inputs.

        Args:
            images: Single image or list of images
            texts: Single text or list of texts
            return_tensors: Return format ("pt" for PyTorch)
            padding: Enable padding
            truncation: Enable truncation
            max_length: Maximum sequence length

        Returns:
            Dictionary of model inputs
        """
        # Ensure list format
        if not isinstance(images, list):
            images = [images]
        if not isinstance(texts, list):
            texts = [texts]

        # Preprocess images
        images = [self.preprocess_image(img) for img in images]

        # Process through Qwen processor
        inputs = self.processor(
            text=texts,
            images=images,
            return_tensors=return_tensors,
            padding=padding,
            truncation=truncation,
            max_length=max_length
        )

        return inputs

    def format_medical_prompt(
        self,
        query: str,
        system_prompt: Optional[str] = None,
        use_causal_structure: bool = True
    ) -> str:
        """
        Format medical reasoning prompt.

        Args:
            query: Clinical question
            system_prompt: Optional system instruction
            use_causal_structure: Include causal reasoning guidance

        Returns:
            Formatted prompt
        """
        if system_prompt is None:
            system_prompt = (
                "You are an expert medical AI assistant specialized in "
                "diagnostic reasoning. Analyze images systematically using "
                "anatomical localization, pathological characterization, "
                "and diagnostic inference."
            )

        if use_causal_structure:
            prompt = f"""{system_prompt}

Question: {query}

Please provide your analysis following this structure:
1. <ANATOMICAL>: Identify relevant anatomical structures
2. <PATHOLOGICAL>: Characterize pathological findings
3. <DIAGNOSTIC>: State diagnostic conclusions
4. Answer: Provide final answer

Begin your analysis:"""
        else:
            prompt = f"""{system_prompt}

Question: {query}

Answer:"""

        return prompt

    def apply_chat_template(
        self,
        messages: List[Dict],
        add_generation_prompt: bool = True
    ) -> str:
        """
        Apply Qwen chat template.

        Args:
            messages: List of message dictionaries
            add_generation_prompt: Add generation trigger

        Returns:
            Formatted chat string
        """
        return self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt
        )

    def prepare_chat_inputs(
        self,
        image: Union[str, Image.Image],
        query: str,
        use_causal_structure: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Prepare inputs for chat-based inference.

        Args:
            image: Medical image
            query: Clinical question
            use_causal_structure: Use causal reasoning format

        Returns:
            Model inputs
        """
        # Preprocess image
        image = self.preprocess_image(image)

        # Format prompt
        prompt = self.format_medical_prompt(query, use_causal_structure=use_causal_structure)

        # Construct messages
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt}
                ]
            }
        ]

        # Apply chat template
        text = self.apply_chat_template(messages)

        # Process inputs
        inputs = self.processor(
            text=[text],
            images=[image],
            return_tensors="pt",
            padding=True
        )

        return inputs

    def extract_visual_features(
        self,
        pixel_values: torch.Tensor,
        model: torch.nn.Module
    ) -> torch.Tensor:
        """
        Extract visual features from images.

        Args:
            pixel_values: Preprocessed image tensor
            model: Qwen model instance

        Returns:
            Visual feature embeddings
        """
        with torch.no_grad():
            # Forward pass through vision encoder
            vision_outputs = model.visual(
                pixel_values=pixel_values,
                output_hidden_states=True
            )

            # Get last layer features
            visual_features = vision_outputs.last_hidden_state

        return visual_features

    def decode_output(
        self,
        output_ids: torch.Tensor,
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = True
    ) -> List[str]:
        """
        Decode model output to text.

        Args:
            output_ids: Generated token IDs
            skip_special_tokens: Remove special tokens
            clean_up_tokenization_spaces: Clean tokenization artifacts

        Returns:
            Decoded text strings
        """
        return self.processor.batch_decode(
            output_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces
        )

    @property
    def vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self.processor.tokenizer)

    @property
    def pad_token_id(self) -> int:
        """Get padding token ID."""
        return self.processor.tokenizer.pad_token_id

    @property
    def eos_token_id(self) -> int:
        """Get EOS token ID."""
        return self.processor.tokenizer.eos_token_id