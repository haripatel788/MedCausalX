"""
Causal Tokenizer for MedCausalX.
Extends Qwen2.5-VL tokenizer with reflective tokens.
"""

from transformers import AutoTokenizer
from typing import List, Dict, Optional


class CausalTokenizer:
    """
    Tokenizer with causal reasoning tokens.

    Special Tokens:
        <CAUSAL>: Initiates causal reasoning mode
        <VERIFY>: Triggers verification and correction
        <ANATOMICAL>: Marks anatomical localization
        <PATHOLOGICAL>: Marks pathological characterization
        <DIAGNOSTIC>: Marks diagnostic conclusion
    """

    # Reflective tokens for causal reasoning
    CAUSAL_TOKENS = [
        "<CAUSAL>",
        "<VERIFY>",
        "<ANATOMICAL>",
        "<PATHOLOGICAL>",
        "<DIAGNOSTIC>",
    ]

    def __init__(
        self,
        base_tokenizer_name: str = "Qwen/Qwen2.5-VL-32B-Instruct",
        add_special_tokens: bool = True
    ):
        """
        Initialize tokenizer with causal tokens.

        Args:
            base_tokenizer_name: Base Qwen tokenizer
            add_special_tokens: Whether to add reflective tokens
        """
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_tokenizer_name,
            trust_remote_code=True
        )

        if add_special_tokens:
            self._add_causal_tokens()

    def _add_causal_tokens(self):
        """Add reflective tokens to vocabulary."""
        special_tokens_dict = {
            "additional_special_tokens": self.CAUSAL_TOKENS
        }

        num_added = self.tokenizer.add_special_tokens(special_tokens_dict)

        print(f"Added {num_added} reflective tokens to vocabulary")
        print(f"Vocabulary size: {len(self.tokenizer)}")

    def encode_causal_sequence(
        self,
        query: str,
        reasoning_biased: str,
        reasoning_gold: str,
        answer: str,
        add_special_tokens: bool = True
    ) -> Dict[str, List[int]]:
        """
        Encode unified causal reasoning sequence.

        Format:
            Query <CAUSAL> R_biased <VERIFY> R_gold Answer: {answer}

        Args:
            query: Clinical question
            reasoning_biased: Preliminary reasoning (may contain errors)
            reasoning_gold: Verified correct reasoning
            answer: Final answer
            add_special_tokens: Add BOS/EOS tokens

        Returns:
            Encoded token IDs and attention mask
        """
        # Construct unified sequence
        sequence = (
            f"Question: {query}\n\n"
            f"<CAUSAL>\n{reasoning_biased}\n\n"
            f"<VERIFY>\n{reasoning_gold}\n\n"
            f"Answer: {answer}"
        )

        # Tokenize
        encoded = self.tokenizer(
            sequence,
            add_special_tokens=add_special_tokens,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=2048
        )

        return {
            "input_ids": encoded["input_ids"][0].tolist(),
            "attention_mask": encoded["attention_mask"][0].tolist(),
            "sequence": sequence
        }

    def encode_inference_prompt(
        self,
        query: str,
        add_special_tokens: bool = True
    ) -> Dict[str, List[int]]:
        """
        Encode query for inference.

        Args:
            query: Clinical question
            add_special_tokens: Add BOS token

        Returns:
            Encoded prompt
        """
        prompt = (
            f"Question: {query}\n\n"
            f"Please analyze using causal reasoning:\n"
            f"<CAUSAL>\n"
        )

        encoded = self.tokenizer(
            prompt,
            add_special_tokens=add_special_tokens,
            return_tensors="pt",
            padding=False
        )

        return {
            "input_ids": encoded["input_ids"][0].tolist(),
            "attention_mask": encoded["attention_mask"][0].tolist(),
            "prompt": prompt
        }

    def decode(
        self,
        token_ids: List[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = True
    ) -> str:
        """Decode token IDs to text."""
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces
        )

    def batch_decode(
        self,
        sequences: List[List[int]],
        skip_special_tokens: bool = False
    ) -> List[str]:
        """Batch decode sequences."""
        return self.tokenizer.batch_decode(
            sequences,
            skip_special_tokens=skip_special_tokens
        )

    def get_token_id(self, token: str) -> Optional[int]:
        """Get token ID for reflective token."""
        if token not in self.CAUSAL_TOKENS:
            return None

        return self.tokenizer.convert_tokens_to_ids(token)

    def get_special_token_ids(self) -> Dict[str, int]:
        """Get all reflective token IDs."""
        return {
            token: self.tokenizer.convert_tokens_to_ids(token)
            for token in self.CAUSAL_TOKENS
        }

    @property
    def vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self.tokenizer)

    @property
    def pad_token_id(self) -> int:
        """Get padding token ID."""
        return self.tokenizer.pad_token_id

    @property
    def eos_token_id(self) -> int:
        """Get end-of-sequence token ID."""
        return self.tokenizer.eos_token_id

    @property
    def bos_token_id(self) -> int:
        """Get beginning-of-sequence token ID."""
        return self.tokenizer.bos_token_id

    def __len__(self):
        return len(self.tokenizer)

    def __call__(self, *args, **kwargs):
        """Forward call to base tokenizer."""
        return self.tokenizer(*args, **kwargs)