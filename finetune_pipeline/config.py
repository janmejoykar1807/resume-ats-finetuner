"""
╔══════════════════════════════════════════════════════════════════════╗
║           AI RESUME BUILDER — Fine-Tuning Configuration             ║
╠══════════════════════════════════════════════════════════════════════╣
║  Central config for all pipeline parameters.                        ║
║  Edit this file to customize model, training, and data settings.    ║
╚══════════════════════════════════════════════════════════════════════╝
"""
import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    """Model selection and architecture settings."""
    
    # ── Base model to fine-tune ──
    # Options (sorted by size — pick based on your GPU VRAM):
    #   "google/flan-t5-small"   ~  300M params  → Needs ~2GB VRAM   (fastest, good for testing)
    #   "google/flan-t5-base"    ~  580M params  → Needs ~4GB VRAM   (recommended starter)
    #   "google/flan-t5-large"   ~ 1.2B params   → Needs ~8GB VRAM   (best quality/cost balance)
    #   "google/flan-t5-xl"      ~ 3.7B params   → Needs ~16GB VRAM  (high quality)
    model_name: str = "google/flan-t5-base"
    
    # Maximum input length (resume + JD combined)
    max_source_length: int = 1024
    
    # Maximum output length (optimized resume)
    max_target_length: int = 768
    
    # Where to save the fine-tuned model
    output_dir: str = "./finetuned_resume_model"
    
    # Whether to use 8-bit quantization (saves VRAM, needs bitsandbytes)
    use_8bit: bool = False


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    
    # ── Core training params ──
    num_epochs: int = 3
    batch_size: int = 4                # Reduce if OOM
    gradient_accumulation_steps: int = 4  # Effective batch = batch_size × this
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06        # % of steps for LR warmup
    
    # ── Optimization ──
    fp16: bool = True                  # Mixed precision (needs GPU with fp16 support)
    bf16: bool = False                 # Use instead of fp16 on Ampere+ GPUs (RTX 30xx/40xx)
    gradient_checkpointing: bool = True  # Saves VRAM at cost of ~20% speed
    
    # ── Evaluation ──
    eval_strategy: str = "steps"
    eval_steps: int = 100
    save_steps: int = 200
    logging_steps: int = 25
    
    # ── Early stopping ──
    early_stopping_patience: int = 3
    
    # ── Reproducibility ──
    seed: int = 42


@dataclass
class DataConfig:
    """Data generation and processing settings."""
    
    # ── Synthetic data generation ──
    num_synthetic_samples: int = 500      # How many training pairs to generate
    train_test_split: float = 0.9         # 90% train, 10% validation
    
    # ── Data paths ──
    raw_data_dir: str = "./data/raw"
    processed_data_dir: str = "./data/processed"
    synthetic_data_path: str = "./data/synthetic_training_data.jsonl"
    
    # ── Resume templates (for synthetic generation) ──
    industries: list = field(default_factory=lambda: [
        "technology", "finance", "healthcare", "marketing", "engineering",
        "data_science", "product_management", "consulting", "education", "sales",
        "operations", "human_resources", "design", "legal", "supply_chain",
    ])
    
    experience_levels: list = field(default_factory=lambda: [
        "entry_level", "mid_level", "senior", "lead", "director",
    ])
    
    # ── Anthropic API for synthetic data generation ──
    anthropic_api_key: str = field(default_factory=lambda: os.environ.get("ANTHROPIC_API_KEY", ""))


@dataclass
class PipelineConfig:
    """Complete pipeline configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    
    # ── Device ──
    device: str = "auto"  # "auto", "cuda", "cpu", "mps" (Apple Silicon)
    
    # ── Logging ──
    log_level: str = "INFO"
    wandb_project: Optional[str] = None  # Set to enable W&B logging
    
    def validate(self):
        """Validate configuration and print warnings."""
        import torch
        
        warnings = []
        
        if self.device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
                vram_gb = torch.cuda.get_device_properties(0).total_mem / 1e9
                print(f"  ✓ GPU detected: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)")
                
                # Recommend model based on VRAM
                if vram_gb < 4 and "base" in self.model.model_name:
                    warnings.append(f"  ⚠ Low VRAM ({vram_gb:.1f}GB). Consider flan-t5-small or enable 8-bit quantization.")
                if vram_gb >= 8 and "small" in self.model.model_name:
                    warnings.append(f"  ℹ You have {vram_gb:.1f}GB VRAM — consider upgrading to flan-t5-large for better quality.")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = "mps"
                print("  ✓ Apple Silicon GPU detected (MPS)")
                self.training.fp16 = False  # MPS doesn't support fp16 well
            else:
                self.device = "cpu"
                warnings.append("  ⚠ No GPU detected. Training will be VERY slow on CPU.")
                self.training.fp16 = False
                self.training.bf16 = False
        
        for w in warnings:
            print(w)
        
        return len(warnings) == 0
