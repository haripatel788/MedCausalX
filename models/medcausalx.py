"""
MedCausalX: Medical Causal Vision-Language Model.
Built on Qwen2.5-VL-32B with adaptive causal reasoning.
"""

import torch
import torch.nn as nn
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model, TaskType
from typing import Dict, Optional, Union, List
from PIL import Image
import re


class MedCausalX(nn.Module):
    """
    Medical causal reasoning model with adaptive reflection.

    Architecture:
        - Base: Qwen2.5-VL-32B
        - Adaptation: LoRA (r=64, α=128)
        - Tokens: <CAUSAL>, <VERIFY> for dynamic reasoning
    """

    def __init__(
            self,
            model_name: str = "Qwen/Qwen2.5-VL-32B-Instruct",
            lora_rank: int = 64,
            lora_alpha: int = 128,
            lora_dropout: float = 0.05,
            load_in_8bit: bool = False,
            device_map: str = "auto",
    ):
        super().__init__()

        # Load base Qwen2.5-VL model
        self.base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            trust_remote_code=True,
            load_in_8bit=load_in_8bit,
        )

        # Initialize processor
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=True
        )

        # Configure LoRA adaptation
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj"],
            bias="none",
        )

        # Apply LoRA
        self.model = get_peft_model(self.base_model, peft_config)

        # Add reflective tokens to vocabulary
        self._add_special_tokens()

        # Generation config
        self.generation_config = {
            "max_new_tokens": 2048,
            "temperature": 0.7,
            "top_p": 0.9,
            "do_sample": True,
            "num_beams": 1,
        }

    def _add_special_tokens(self):
        """Add <CAUSAL> and <VERIFY> tokens to vocabulary."""
        special_tokens = {
            "additional_special_tokens": ["<CAUSAL>", "<VERIFY>", "<ANATOMICAL>", "<PATHOLOGICAL>", "<DIAGNOSTIC>"]
        }

        num_added = self.processor.tokenizer.add_special_tokens(special_tokens)

        if num_added > 0:
            self.model.resize_token_embeddings(len(self.processor.tokenizer))

    def forward(
            self,
            pixel_values: Optional[torch.Tensor] = None,
            input_ids: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            labels: Optional[torch.Tensor] = None,
            causal_mode: bool = False,
            verification_mode: bool = False,
            **kwargs
    ):
        """
        Forward pass with optional causal/verification modes.

        Args:
            pixel_values: Image tensor [B, C, H, W]
            input_ids: Token IDs [B, L]
            attention_mask: Attention mask [B, L]
            labels: Target labels [B, L]
            causal_mode: Enable causal reasoning extraction
            verification_mode: Enable verification step extraction

        Returns:
            Model outputs with optional causal features
        """
        outputs = self.model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=causal_mode or verification_mode,
            **kwargs
        )

        if causal_mode and outputs.hidden_states is not None:
            # Extract features at reflective token positions
            outputs["anatomical_features"] = self._extract_token_features(
                outputs.hidden_states, input_ids, "<ANATOMICAL>"
            )
            outputs["pathological_features"] = self._extract_token_features(
                outputs.hidden_states, input_ids, "<PATHOLOGICAL>"
            )
            outputs["diagnostic_features"] = self._extract_token_features(
                outputs.hidden_states, input_ids, "<DIAGNOSTIC>"
            )

        return outputs

    def _extract_token_features(
            self,
            hidden_states: tuple,
            input_ids: torch.Tensor,
            token: str
    ) -> Optional[torch.Tensor]:
        """Extract hidden states at specific token positions."""
        token_id = self.processor.tokenizer.convert_tokens_to_ids(token)
        mask = (input_ids == token_id)

        if not mask.any():
            return None

        # Use last layer hidden states
        last_hidden = hidden_states[-1]
        return last_hidden[mask]

    @torch.no_grad()
    def diagnose(
            self,
            image: Union[str, Image.Image],
            query: str,
            return_reasoning: bool = True,
            **generation_kwargs
    ) -> Dict:
        """
        Perform medical diagnosis with causal reasoning.

        Args:
            image: Image path or PIL Image
            query: Clinical question
            return_reasoning: Whether to return causal chain
            **generation_kwargs: Override generation parameters

        Returns:
            Dictionary containing answer and optional reasoning
        """
        # Load image if path provided
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")

        # Construct prompt with unified structure
        prompt = self._construct_prompt(query)

        # Prepare inputs
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt}
                ]
            }
        ]

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.processor(
            text=[text],
            images=[image],
            return_tensors="pt",
            padding=True
        ).to(self.model.device)

        # Update generation config
        gen_config = self.generation_config.copy()
        gen_config.update(generation_kwargs)

        # Generate response
        output_ids = self.model.generate(
            **inputs,
            **gen_config,
            pad_token_id=self.processor.tokenizer.pad_token_id,
            eos_token_id=self.processor.tokenizer.eos_token_id,
        )

        # Decode output
        generated_text = self.processor.batch_decode(
            output_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False
        )[0]

        # Parse response
        result = self._parse_response(generated_text)

        if not return_reasoning:
            return {"answer": result.get("answer", "")}

        return result

    def _construct_prompt(self, query: str) -> str:
        """
        Construct unified prompt with causal structure.

        The prompt guides the model to:
        1. Use <CAUSAL> for preliminary reasoning
        2. Use <VERIFY> for self-correction
        3. Provide final answer
        """
        prompt = f"""Question: {query}

Please analyze this medical image and provide a diagnosis following this structure:

1. First, use <CAUSAL> tag to begin causal reasoning:
   - <ANATOMICAL>: Identify relevant anatomical structures and their locations
   - <PATHOLOGICAL>: Characterize pathological findings based on anatomical observations
   - <DIAGNOSTIC>: Draw diagnostic conclusions from pathological analysis

2. Then, use <VERIFY> tag to verify and refine your reasoning if needed.

3. Finally, provide your answer after stating "Answer:"

Let's begin:"""

        return prompt

    def _parse_response(self, text: str) -> Dict:
        """
        Parse model response into structured components.

        Extracts:
            - Anatomical analysis
            - Pathological characterization
            - Diagnostic reasoning
            - Final answer
        """
        result = {
            "raw_response": text,
            "anatomical": "",
            "pathological": "",
            "diagnostic": "",
            "verification": "",
            "answer": ""
        }

        # Extract anatomical section
        anat_match = re.search(
            r"<ANATOMICAL>(.*?)(?:<PATHOLOGICAL>|<DIAGNOSTIC>|<VERIFY>|$)",
            text,
            re.DOTALL
        )
        if anat_match:
            result["anatomical"] = anat_match.group(1).strip()

        # Extract pathological section
        path_match = re.search(
            r"<PATHOLOGICAL>(.*?)(?:<DIAGNOSTIC>|<VERIFY>|$)",
            text,
            re.DOTALL
        )
        if path_match:
            result["pathological"] = path_match.group(1).strip()

        # Extract diagnostic section
        diag_match = re.search(
            r"<DIAGNOSTIC>(.*?)(?:<VERIFY>|Answer:|$)",
            text,
            re.DOTALL
        )
        if diag_match:
            result["diagnostic"] = diag_match.group(1).strip()

        # Extract verification
        verify_match = re.search(
            r"<VERIFY>(.*?)(?:Answer:|$)",
            text,
            re.DOTALL
        )
        if verify_match:
            result["verification"] = verify_match.group(1).strip()

        # Extract final answer
        answer_match = re.search(r"Answer:\s*(.+?)(?:\n\n|$)", text, re.DOTALL)
        if answer_match:
            result["answer"] = answer_match.group(1).strip()

        # Build causal chain representation
        result["causal_chain"] = self._format_causal_chain(result)

        return result

    def _format_causal_chain(self, parsed: Dict) -> str:
        """Format causal reasoning chain for display."""
        chain_parts = []

        if parsed["anatomical"]:
            chain_parts.append(f"Anatomical: {parsed['anatomical'][:100]}...")
        if parsed["pathological"]:
            chain_parts.append(f"Pathological: {parsed['pathological'][:100]}...")
        if parsed["diagnostic"]:
            chain_parts.append(f"Diagnostic: {parsed['diagnostic'][:100]}...")

        return " → ".join(chain_parts) if chain_parts else "No causal chain generated"

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, **kwargs):
        """Load model from checkpoint."""
        model = cls(**kwargs)

        # Load trained weights
        state_dict = torch.load(
            f"{checkpoint_path}/pytorch_model.bin",
            map_location="cpu"
        )
        model.model.load_state_dict(state_dict, strict=False)

        return model

    def save_pretrained(self, save_path: str):
        """Save model checkpoint."""
        self.model.save_pretrained(save_path)
        self.processor.save_pretrained(save_path)

    def get_trainable_parameters(self):
        """Count trainable parameters."""
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())

        return {
            "trainable": trainable,
            "total": total,
            "percentage": 100 * trainable / total
        }