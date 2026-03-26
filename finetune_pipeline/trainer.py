"""
╔══════════════════════════════════════════════════════════════════════╗
║            MODULE 2: FINE-TUNING TRAINER                            ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  This module handles the actual model training using HuggingFace.    ║
║                                                                      ║
║  WHAT IS FINE-TUNING? (Beginner Explanation)                         ║
║  ─────────────────────────────────────────────                       ║
║  Pre-trained models like FLAN-T5 already understand language.        ║
║  Fine-tuning teaches them YOUR specific task:                        ║
║                                                                      ║
║    Pre-trained T5: "I know language, grammar, and general tasks"     ║
║              │                                                       ║
║              ▼ fine-tune on your (resume, JD) → optimized pairs      ║
║              │                                                       ║
║    Your Model: "I know how to optimize resumes for ATS!"             ║
║                                                                      ║
║  Think of it like this: a chef (pre-trained) already knows cooking.  ║
║  Fine-tuning is teaching them YOUR restaurant's specific recipes.    ║
║                                                                      ║
║  MODEL CHOICE: FLAN-T5                                               ║
║  ─────────────────────────                                           ║
║  We use FLAN-T5 because:                                             ║
║  1. It's a seq2seq model (input text → output text), perfect for     ║
║     "take resume+JD → produce optimized resume"                      ║
║  2. FLAN instruction-tuning means it already follows instructions    ║
║  3. Multiple sizes: small (300M) → xl (3.7B) to fit any GPU         ║
║  4. Apache 2.0 license → free for commercial use                     ║
║  5. Excellent at text rewriting/transformation tasks                 ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import os
import json
import logging
from typing import Optional
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    GenerationConfig,
)
from datasets import load_dataset

from config import PipelineConfig, ModelConfig, TrainingConfig

logger = logging.getLogger(__name__)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DATASET CLASS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class ResumeDataset(Dataset):
    """
    PyTorch Dataset for resume optimization training pairs.
    
    HOW TOKENIZATION WORKS (Beginner):
    ───────────────────────────────────
    Models don't understand text directly. They need numbers.
    Tokenization converts: "Hello world" → [15496, 1917]
    
    For seq2seq (T5):
    - input_ids: tokenized source (resume + JD)       → fed to ENCODER
    - labels:    tokenized target (optimized resume)   → fed to DECODER
    
    The model learns to produce the right labels given the input_ids.
    """
    
    def __init__(self, data_path: str, tokenizer, max_source_len: int, max_target_len: int,
                 split: str = "train", train_ratio: float = 0.9):
        """
        Args:
            data_path: Path to JSONL file with {"source": ..., "target": ...} lines
            tokenizer: HuggingFace tokenizer
            max_source_len: Max tokens for input (resume + JD)
            max_target_len: Max tokens for output (optimized resume)
            split: "train" or "eval"
            train_ratio: Fraction of data to use for training
        """
        self.tokenizer = tokenizer
        self.max_source_len = max_source_len
        self.max_target_len = max_target_len
        
        # Load all data
        all_samples = []
        with open(data_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    all_samples.append(json.loads(line))
        
        # Split into train/eval
        split_idx = int(len(all_samples) * train_ratio)
        if split == "train":
            self.samples = all_samples[:split_idx]
        else:
            self.samples = all_samples[split_idx:]
        
        logger.info(f"  Loaded {len(self.samples)} samples for {split} split")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """
        Return a single tokenized training example.
        
        IMPORTANT: Labels with -100 are ignored by the loss function.
        This is how we tell the model "don't learn from padding tokens."
        """
        sample = self.samples[idx]
        
        # Tokenize source (encoder input)
        source_encoding = self.tokenizer(
            sample["source"],
            max_length=self.max_source_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        # Tokenize target (decoder output / labels)
        target_encoding = self.tokenizer(
            sample["target"],
            max_length=self.max_target_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        # Replace padding token IDs with -100 (ignored in loss)
        labels = target_encoding["input_ids"].squeeze()
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {
            "input_ids": source_encoding["input_ids"].squeeze(),
            "attention_mask": source_encoding["attention_mask"].squeeze(),
            "labels": labels,
        }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TRAINER CLASS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class ResumeFineTuner:
    """
    Handles the complete fine-tuning workflow:
    
    1. Load pre-trained model + tokenizer
    2. Prepare datasets
    3. Configure training arguments
    4. Train with evaluation and early stopping
    5. Save the fine-tuned model
    6. Run inference on new inputs
    
    TRAINING LOOP EXPLAINED (Beginner):
    ─────────────────────────────────────
    Each training step does:
    1. Take a batch of (input, target) pairs
    2. Feed input through the encoder → get a representation
    3. Feed target through the decoder → predict next token
    4. Compare prediction vs actual → compute loss
    5. Backpropagate → update model weights
    6. Repeat for all batches = 1 epoch
    7. Repeat for num_epochs epochs
    
    The loss decreases over time = the model is learning!
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.trainer = None
    
    def setup(self):
        """Load model and tokenizer."""
        print(f"\n  Loading model: {self.config.model.model_name}")
        print(f"  Device: {self.config.device}")
        
        # ── Load Tokenizer ──
        # The tokenizer converts text ↔ token IDs
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model.model_name,
            model_max_length=self.config.model.max_source_length,
        )
        
        # ── Load Model ──
        model_kwargs = {}
        
        if self.config.model.use_8bit:
            # 8-bit quantization: reduces VRAM by ~50% at small quality cost
            # Needs: pip install bitsandbytes
            try:
                from transformers import BitsAndBytesConfig
                model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
                print("  ✓ 8-bit quantization enabled")
            except ImportError:
                print("  ⚠ bitsandbytes not installed. Running without quantization.")
        
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.config.model.model_name,
            **model_kwargs,
        )
        
        # Enable gradient checkpointing (saves VRAM)
        if self.config.training.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"  ✓ Model loaded: {total_params/1e6:.1f}M total params, {trainable_params/1e6:.1f}M trainable")
        
        return self
    
    def prepare_data(self, data_path: str):
        """Create train and eval datasets."""
        print(f"\n  Preparing datasets from: {data_path}")
        
        self.train_dataset = ResumeDataset(
            data_path=data_path,
            tokenizer=self.tokenizer,
            max_source_len=self.config.model.max_source_length,
            max_target_len=self.config.model.max_target_length,
            split="train",
            train_ratio=self.config.data.train_test_split,
        )
        
        self.eval_dataset = ResumeDataset(
            data_path=data_path,
            tokenizer=self.tokenizer,
            max_source_len=self.config.model.max_source_length,
            max_target_len=self.config.model.max_target_length,
            split="eval",
            train_ratio=self.config.data.train_test_split,
        )
        
        print(f"  ✓ Train samples: {len(self.train_dataset)}")
        print(f"  ✓ Eval samples:  {len(self.eval_dataset)}")
        
        return self
    
    def train(self):
        """
        Run the fine-tuning training loop.
        
        WHAT HAPPENS INSIDE (Beginner):
        ─────────────────────────────────
        1. Seq2SeqTrainer manages the entire training loop
        2. DataCollatorForSeq2Seq handles batching and padding
        3. EarlyStoppingCallback stops if eval loss plateaus
        4. Checkpoints are saved periodically
        5. Best model is loaded at the end
        """
        tc = self.config.training
        mc = self.config.model
        
        print(f"\n{'='*60}")
        print(f"  STARTING FINE-TUNING")
        print(f"{'='*60}")
        print(f"  Model:          {mc.model_name}")
        print(f"  Epochs:         {tc.num_epochs}")
        print(f"  Batch size:     {tc.batch_size} (effective: {tc.batch_size * tc.gradient_accumulation_steps})")
        print(f"  Learning rate:  {tc.learning_rate}")
        print(f"  FP16:           {tc.fp16}")
        print(f"  Device:         {self.config.device}")
        print(f"{'='*60}\n")
        
        # ── Training Arguments ──
        training_args = Seq2SeqTrainingArguments(
            output_dir=mc.output_dir,
            
            # Training
            num_train_epochs=tc.num_epochs,
            per_device_train_batch_size=tc.batch_size,
            per_device_eval_batch_size=tc.batch_size,
            gradient_accumulation_steps=tc.gradient_accumulation_steps,
            learning_rate=tc.learning_rate,
            weight_decay=tc.weight_decay,
            warmup_ratio=tc.warmup_ratio,
            
            # Precision
            fp16=tc.fp16 and self.config.device == "cuda",
            bf16=tc.bf16 and self.config.device == "cuda",
            
            # Evaluation & Saving
            eval_strategy=tc.eval_strategy,
            eval_steps=tc.eval_steps,
            save_steps=tc.save_steps,
            save_total_limit=3,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            
            # Logging
            logging_steps=tc.logging_steps,
            logging_first_step=True,
            report_to="wandb" if self.config.wandb_project else "none",
            
            # Generation during eval
            predict_with_generate=True,
            generation_max_length=mc.max_target_length,
            
            # Reproducibility
            seed=tc.seed,
            data_seed=tc.seed,
            
            # Performance
            dataloader_num_workers=2,
            remove_unused_columns=False,
        )
        
        # ── Data Collator ──
        # Handles dynamic padding within each batch
        data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.tokenizer,
            model=self.model,
            label_pad_token_id=-100,
            pad_to_multiple_of=8,  # Efficient for GPU
        )
        
        # ── Callbacks ──
        callbacks = []
        if tc.early_stopping_patience > 0:
            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=tc.early_stopping_patience,
                    early_stopping_threshold=0.001,
                )
            )
        
        # ── Create Trainer ──
        self.trainer = Seq2SeqTrainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            callbacks=callbacks,
        )
        
        # ── Train! ──
        print("  Starting training...\n")
        train_result = self.trainer.train()
        
        # ── Save final model ──
        print(f"\n  Saving model to {mc.output_dir}...")
        self.trainer.save_model(mc.output_dir)
        self.tokenizer.save_pretrained(mc.output_dir)
        
        # Save training metrics
        metrics = train_result.metrics
        self.trainer.log_metrics("train", metrics)
        self.trainer.save_metrics("train", metrics)
        
        print(f"\n  ✓ Training complete!")
        print(f"    Final train loss: {metrics.get('train_loss', '?'):.4f}")
        print(f"    Total steps:      {metrics.get('train_steps', '?')}")
        print(f"    Model saved to:   {mc.output_dir}")
        
        return metrics
    
    def evaluate(self):
        """Run evaluation on the held-out validation set."""
        if self.trainer is None:
            raise RuntimeError("Must call train() before evaluate()")
        
        print("\n  Running evaluation...")
        metrics = self.trainer.evaluate()
        self.trainer.log_metrics("eval", metrics)
        
        print(f"  ✓ Eval loss: {metrics.get('eval_loss', '?'):.4f}")
        return metrics
    
    def generate(self, resume_text: str, jd_text: str, num_beams: int = 4) -> str:
        """
        Generate an optimized resume using the fine-tuned model.
        
        INFERENCE EXPLAINED (Beginner):
        ─────────────────────────────────
        1. Tokenize the input (resume + JD)
        2. Feed through the encoder → get encoded representation
        3. Decoder generates output tokens one at a time
        4. Beam search explores multiple possibilities simultaneously
        5. Return the best sequence found
        
        num_beams: Higher = better quality but slower (4 is a good default)
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call setup() first.")
        
        # Format input
        source = (
            "Optimize this resume for ATS compatibility with the given job description. "
            "Use strong action verbs, quantify achievements, integrate relevant keywords, "
            "and structure with standard ATS section headers.\n\n"
            f"RESUME:\n{resume_text}\n\n"
            f"JOB DESCRIPTION:\n{jd_text}\n\n"
            "OPTIMIZED RESUME:"
        )
        
        # Tokenize
        inputs = self.tokenizer(
            source,
            max_length=self.config.model.max_source_length,
            truncation=True,
            return_tensors="pt",
        ).to(self.config.device if self.config.device != "cpu" else "cpu")
        
        # Generate
        self.model.eval()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=self.config.model.max_target_length,
                num_beams=num_beams,
                length_penalty=1.0,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
        
        # Decode
        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return result
    
    @classmethod
    def load_trained(cls, model_dir: str, device: str = "auto") -> 'ResumeFineTuner':
        """
        Load a previously fine-tuned model for inference.
        
        Usage:
            tuner = ResumeFineTuner.load_trained("./finetuned_resume_model")
            result = tuner.generate(resume_text, jd_text)
        """
        config = PipelineConfig()
        config.model.model_name = model_dir
        config.model.output_dir = model_dir
        config.device = device
        config.validate()
        
        tuner = cls(config)
        
        print(f"  Loading fine-tuned model from: {model_dir}")
        tuner.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        tuner.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
        
        if config.device not in ("cpu",):
            tuner.model = tuner.model.to(config.device)
        
        print(f"  ✓ Model loaded on {config.device}")
        return tuner
