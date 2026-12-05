"""Configuration dataclasses for BuddhaWM (Mamba-3 RoPE Masked Joint World-Action Diffusion with SIGReg)."""

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

MODEL_NAME = "BuddhaWM"

REPO_ROOT = Path(__file__).resolve().parent
_DEFAULT_SWM_HOME = Path("/workspace/swm_home") if Path("/workspace/swm_home").exists() else (Path.home() / ".stable-wm")
SWM_HOME = Path(os.environ.get("STABLEWM_HOME", str(_DEFAULT_SWM_HOME)))
_DEFAULT_PUSHT_DIR = Path("/workspace/data_ext/pusht") if Path("/workspace/data_ext/pusht").exists() else (SWM_HOME / "datasets")
PUSHT_DATA_DIR = Path(os.environ.get("PUSHT_DATA_DIR", str(_DEFAULT_PUSHT_DIR)))


def _resolve_pusht_h5() -> str:
    for candidate in (
        PUSHT_DATA_DIR / "pusht_expert_train.h5",
        SWM_HOME / "datasets" / "pusht_expert_train.h5",
        SWM_HOME / "datasets" / "pusht.h5",
    ):
        if candidate.exists():
            return str(candidate)
    return str(SWM_HOME / "datasets" / "pusht_expert_train.h5")


@dataclass
class ModelConfig:
    # Siamese Vision Encoder (exact LeWM ViT-Tiny scratch backbone)
    vit_size: str = "tiny"
    patch_size: int = 14
    img_size: int = 224
    vit_embed_dim: int = 192
    world_dim: int = 192
    proj_hidden_dim: int = 2048

    # Temporal grid: T world tokens [W_0..W_{T-1}] + T action blocks [A_0..A_{T-1}]
    # With frameskip=5 and T=6: W_0 -> A_0 -> W_1 -> ... -> A_4 -> W_5 spans 25 env steps (exact LeWM horizon)
    num_steps: int = 6
    frameskip: int = 5
    raw_action_dim: int = 2

    # Joint Bidirectional Diffusion Transformer (AdaLN-Zero Rectified Flow)
    d_model: int = 384
    depth: int = 6
    heads: int = 6
    mlp_dim: int = 1536
    dropout: float = 0.05
    # Mamba-3-style temporal + action-driven cumulative RoPE base frequency
    rope_base: float = 100.0

    # SIGReg (exact LeWM kwargs)
    sigreg_knots: int = 17
    sigreg_num_proj: int = 1024

    @property
    def frame_latent_dim(self) -> int:
        return self.world_dim  # one CLS token per frame

    @property
    def action_block_dim(self) -> int:
        return self.frameskip * self.raw_action_dim  # 10


TASK_SPECS = {
    "pusht": {
        "h5_path": _resolve_pusht_h5(),
        "raw_action_dim": 2,
        "goal_offsets_exclude": [25],
        "use_mmap": True,
    },
    "tworoom": {
        "h5_path": str(SWM_HOME / "datasets" / "tworoom.h5"),
        "raw_action_dim": 2,
        "goal_offsets_exclude": [25, 100],
        "use_mmap": False,
    },
    "reacher": {
        "h5_path": str(SWM_HOME / "datasets" / "reacher.h5"),
        "raw_action_dim": 2,
        "goal_offsets_exclude": [25],
        "use_mmap": False,
    },
    "cube": {
        "h5_path": str(SWM_HOME / "datasets" / "cube.h5"),
        "raw_action_dim": 5,
        "goal_offsets_exclude": [25],
        "use_mmap": False,
    },
    "puzzle": {
        "h5_path": str(SWM_HOME / "datasets" / "puzzle_expert.h5"),
        "raw_action_dim": 5,
        "goal_offsets_exclude": [25],
        "use_mmap": False,
    },
    "drawer": {
        "h5_path": str(SWM_HOME / "datasets" / "drawer.h5"),
        "raw_action_dim": 22,
        "goal_offsets_exclude": [50],
        "use_mmap": False,
    },
}


@dataclass
class DataConfig:
    task: str = "pusht"
    data_dir: str = str(PUSHT_DATA_DIR)
    h5_name: str = "pusht_expert_train.h5"
    pixels_npy: str = "pixels_u8.npy"
    meta_npz: str = "meta.npz"
    num_steps: int = 6
    frameskip: int = 5

    # Zero-leakage episode split (excludes all 50 LeWM seed=42 eval episodes + 450 val episodes)
    seed: int = 3072
    lewm_eval_seed: int = 42
    lewm_eval_num: int = 50
    lewm_goal_offset: int = 25
    extra_val_episodes: int = 450

    # Masking ("빵꾸 뚫기") mixture probabilities
    prob_goal_inpaint: float = 0.30   # W_0 + W_goal visible, rest W & A masked (planning!)
    prob_forward: float = 0.25        # W_0..W_c + all A visible, future W masked (forward dynamics!)
    prob_inverse: float = 0.15        # All W visible, all A masked (inverse dynamics!)
    prob_random_holes: float = 0.30   # Arbitrary holes across BOTH W and A rows!

    # Within goal_inpaint, fraction that uses goal-clamped variable horizon to slot W_{T-1}
    prob_clamped_goal: float = 0.50


@dataclass
class TrainConfig:
    run_name: str = "buddhawm_pusht_15k"
    output_dir: str = str(REPO_ROOT / "runs")
    seed: int = 3072

    batch_size: int = 64  # Per GPU (2 GPUs -> global batch 128, exact LeWM!)
    num_workers: int = 6
    max_steps: int = 20000
    warmup_steps: int = 1000
    lr: float = 1e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-3
    grad_clip: float = 1.0
    precision: str = "bf16"
    ema_decay: float = 0.995

    # Loss weights
    world_loss_weight: float = 1.0
    action_loss_weight: float = 1.0
    sigreg_weight: float = 0.09  # Exact LeWM SIGReg weight!
    prob_t_zero: float = 0.15    # Extra mass at t=0 for sharp 1-step & initial velocity

    # Logging & checkpointing
    log_every: int = 100
    val_every: int = 2000
    val_batches: int = 30
    save_every: int = 5000
    samples_per_epoch: int = 200000

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def to_dict(self) -> dict:
        return asdict(self)
