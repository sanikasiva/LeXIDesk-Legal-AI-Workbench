import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import warnings
import re

class PegasusSummarizer:
    def __init__(self, model_name="nsi319/legal-pegasus"):
        self.tokenizer = None
        self.model = None
        self.model_name = model_name
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )

    def load_model(self):
        if self.tokenizer is None or self.model is None:
            print(f"Loading {self.model_name}...")

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name
            )

            # Use FP16 on GPU for faster inference
            dtype = (
                torch.float16
                if torch.cuda.is_available()
                else torch.float32
            )

            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_name,
                torch_dtype=dtype
            ).to(self.device)

            self.model.eval()
            print("Model loaded successfully.")
    
    def trim_to_last_complete_sentence(self, text):
        text = text.strip()

        # Find last sentence-ending punctuation
        matches = list(re.finditer(r'[.!?]', text))

        if matches:
            last_end = matches[-1].end()
            return text[:last_end]

        return text

    def summarize(
        self,
        text,
        min_length_ratio=0.40,
        max_length_ratio=0.75
    ):
        self.load_model()

        if not text or len(text.strip()) == 0:
            return ""

        # Tokenize input
        input_tokenized = self.tokenizer.encode(
            text,
            return_tensors='pt',
            max_length=1024,
            truncation=True
        ).to(self.device)

        input_len = input_tokenized.shape[1]

        # Better summary length control
        calc_min_length = max(
            40,
            int(input_len * min_length_ratio)
        )

        calc_max_length = max(
            calc_min_length + 40,
            int(input_len * max_length_ratio)
        )

        calc_max_length = min(calc_max_length, 512)

        # Deterministic summarization
        with torch.no_grad():
            summary_ids = self.model.generate(
                input_tokenized,

                # Deterministic decoding
                do_sample=False,
                num_beams=5,

                # Quality controls
                repetition_penalty=1.25,
                no_repeat_ngram_size=4,
                length_penalty=1.0,
                early_stopping=False,

                # Length control
                min_length=calc_min_length,
                max_length=calc_max_length
            )

        summary = self.tokenizer.decode(
            summary_ids[0],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )

        summary = summary.replace("<n>", " ")
        summary = " ".join(summary.split())

        summary = self.trim_to_last_complete_sentence(summary)

        return summary