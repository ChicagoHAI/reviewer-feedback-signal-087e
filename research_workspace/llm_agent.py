from __future__ import annotations

import re
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data_utils import Question


ANSWER_SYSTEM_PROMPT = (
    "You are a research agent who must answer and self-review each prompt."
    " Provide concise reasoning (<=120 words). If choices are listed, cite the"
    " best option letter explicitly using 'Final Choice: <LETTER>'. For numeric"
    " tasks, always end with 'Final Answer: <value>'. After answering, grade"
    " yourself with `Review Score: <1-5>` (5 = correct & novel, 1 = incorrect)"
    " and justify in `Review Notes:` (<=30 words).\n"
    "Output template (use all labels exactly once):\n"
    "Thought: <reasoning>\n"
    "Answer: <final declarative sentence>\n"
    "Final Choice: <LETTER or N/A>\n"
    "Final Answer: <value or N/A>\n"
    "Review Score: <integer 1-5>\n"
    "Review Notes: <justification>"
)

@dataclass
class LLMConfig:
    model_name: str = "Qwen/Qwen2-1.5B-Instruct"
    max_new_tokens: int = 160
    temperature: float = 0.4
    top_p: float = 0.9


_HF_CACHE = Path(".cache/hf")
(_HF_CACHE / "transformers").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(_HF_CACHE))
os.environ.setdefault("TRANSFORMERS_CACHE", str(_HF_CACHE / "transformers"))


class ChatModel:
    """Minimal chat wrapper supporting answer + review generation."""

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name, device_map="cpu"
        )
        self.model.eval()

    def _chat(
        self,
        system_prompt: str,
        user_content: str,
        temperature: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
        return_scores: bool = False,
    ) -> Dict[str, object]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        )
        attention_mask = torch.ones_like(inputs)
        input_length = inputs.shape[-1]
        gen_kwargs = {
            "temperature": temperature or self.config.temperature,
            "max_new_tokens": max_new_tokens or self.config.max_new_tokens,
            "top_p": self.config.top_p,
            "do_sample": True,
        }
        with torch.no_grad():
            if return_scores:
                outputs = self.model.generate(
                    inputs,
                    attention_mask=attention_mask,
                    return_dict_in_generate=True,
                    output_scores=True,
                    **gen_kwargs,
                )
                sequences = outputs.sequences
                scores = outputs.scores
            else:
                sequences = self.model.generate(
                    inputs,
                    attention_mask=attention_mask,
                    **gen_kwargs,
                )
                scores = None
        generated = sequences[:, input_length:]
        text = self.tokenizer.decode(generated[0], skip_special_tokens=True).strip()
        logprobs: Optional[List[float]] = None
        if scores is not None:
            logprobs = []
            for step_score, token_id in zip(scores, generated[0]):
                logp = torch.log_softmax(step_score, dim=-1)[0, token_id].item()
                logprobs.append(logp)
        return {"text": text, "logprobs": logprobs}

    def generate_answer(self, question: Question) -> Dict:
        lines = [f"Domain: {question.domain.upper()}", f"Question: {question.prompt}"]
        if question.options:
            letters = ["A", "B", "C", "D", "E", "F"]
            opts = [
                f"{letters[idx]}. {text}" for idx, text in enumerate(question.options)
            ]
            lines.append("Options:\n" + "\n".join(opts))
        user_prompt = "\n".join(lines)
        result = self._chat(ANSWER_SYSTEM_PROMPT, user_prompt, return_scores=True)
        formatted = self._trim_answer_text(result["text"])
        choice = self._parse_choice(formatted)
        value = self._parse_numeric(formatted)
        review_score = self._score_from_logprobs(result["logprobs"])
        review_notes = f"Mean logprob {self._mean_logprob(result['logprobs']):.3f}"
        return {
            "answer_text": formatted,
            "predicted_choice": choice,
            "predicted_value": value,
            "review_score": review_score,
            "review_text": review_notes,
        }

    @staticmethod
    def _parse_choice(text: str) -> Optional[str]:
        match = re.search(r"Final Choice\s*:\s*([A-F])", text, re.IGNORECASE)
        if match:
            return match.group(1).upper()
        match = re.search(r"Option\s+([A-F])", text, re.IGNORECASE)
        if match:
            return match.group(1).upper()
        match = re.search(r"\b([A-F])\b", text)
        if match:
            return match.group(1).upper()
        return None

    @staticmethod
    def _parse_numeric(text: str) -> Optional[str]:
        match = re.search(r"Final Answer\s*:\s*([-\d\./]+)", text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        matches = re.findall(r"-?\d+(?:\.\d+)?", text)
        if matches:
            return matches[-1]
        return None

    @staticmethod
    def _trim_answer_text(text: str) -> str:
        stripped = text.strip()
        if "Thought:" in stripped:
            return stripped[stripped.index("Thought:") :].strip()
        return stripped

    @staticmethod
    def _mean_logprob(logprobs: Optional[List[float]]) -> float:
        if not logprobs:
            return -5.0
        return sum(logprobs) / len(logprobs)

    def _score_from_logprobs(self, logprobs: Optional[List[float]]) -> float:
        mean_lp = self._mean_logprob(logprobs)
        confidence = max(0.0, min(1.0, 1.0 + mean_lp / 5.0))
        return 1.0 + 4.0 * confidence
