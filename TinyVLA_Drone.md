# TinyVLA Drone — Vision-Language-Action Policy

A lightweight VLA model for UAV control trained on the [UAV-Flow dataset](https://huggingface.co/datasets/wangxiangyu0814/UAV-Flow). The model fuses a frozen ViT-DINO vision encoder with a frozen T5-small language encoder via LoRA-equipped fusion layers, then decodes a probabilistic 16-step action horizon (vx, vy, vz, yaw).

---

## Architecture

```
Front Camera Image ──► VisionEncoder (ViT-DINO small, last 2 blocks unfrozen)
                                      │
Instruction Text ────► LanguageEncoder (T5-small, frozen)
                                      │
                        FeatureFusion (LoRA Linear layers)
                                      │
                         PolicyDecoder (MLP → mean + logvar)
                                      │
                        16 × 4 action sequence (vx, vy, vz, yaw)
```

### Components

| Component | Details |
|---|---|
| Vision encoder | `vit_small_patch16_224.dino` via `timm`; last 2 transformer blocks + norm unfrozen |
| Language encoder | `google-t5/t5-small` via `transformers`; fully frozen |
| Fusion | 3-layer MLP with LoRA (rank 4), LayerNorm, GELU, Dropout |
| Decoder | 4-layer MLP → mean head + logvar head, both reshaped to `[B, 16, 4]` |
| Action space | `[vx, vy, vz, yaw]` — clipped and normalized to `[-1, 1]` |

---

## Dataset

**[wangxiangyu0814/UAV-Flow](https://huggingface.co/datasets/wangxiangyu0814/UAV-Flow)**

- 54 parquet shards loaded one at a time (shard streaming)
- 2,000 samples per shard; 95/5 train/val split per shard
- Images: letterboxed to 224×224, ImageNet-normalized
- Actions: 16-step horizon sampled randomly from each flight log
- Action normalization: `vx/3`, `vy/3`, `vz/1`, `yaw/180`

---

## Training

### Configuration

```python
MODEL_CONFIG = ModelConfig(
    vision_model="vit_small_patch16_224.dino",
    language_model="google-t5/t5-small",
    vision_feature_dim=384,
    language_feature_dim=512,
    fusion_dim=512,
)

TRAINING_CONFIG = {
    'batch_size': 8,
    'num_epochs': 50,
    'epochs_per_shard': 2,
    'learning_rate': 1e-4,
    'weight_decay': 1e-5,
    'warmup_epochs': 1,
    'patience': 5,
    'image_size': 224,
    'checkpoint_dir': '/kaggle/working/checkpoints',
}
```

### Loss Function

Negative log-likelihood over the predicted Gaussian distribution with a soft variance-floor penalty:

```
loss = 0.5 * (logvar + (target - mean)² / (exp(logvar) + ε))
     + 0.1 * relu(-logvar - 4.0)   # prevents variance collapse
```

`logvar` is clamped to `[-4, 2]` to stabilize training.

### LR Schedule

Cosine decay with linear warmup over the first 2 chunks (~474 steps). The scheduler is created once and stepped every batch across all shards.

### Checkpointing & Resumption

`TrainingState` persists to `training_state.json` every 10 batches, tracking:
- Current shard index (`current_file_idx`)
- Global step and samples seen
- Per-epoch train/val loss and LR history
- Best loss and patience counter

A per-shard `.pth` checkpoint is saved after each shard completes.

---

## Setup & Installation

```bash
pip install timm transformers h5py tqdm tensorboard opencv-python datasets loralib pillow
```

### HuggingFace Authentication (Kaggle)

```python
from kaggle_secrets import UserSecretsClient
from huggingface_hub import login

secrets = UserSecretsClient()
login(token=secrets.get_secret("HF_TOKEN"))
```

---

## Usage

### Training

```python
# Run full training loop across all 54 shards
for file_idx in range(start_file, len(all_parquet_files)):
    dataset = UAVFlowShardDataset(REPO_ID, file_idx=file_idx, max_samples=2000)
    # ... split, train, validate, checkpoint
```

### Inference

```python
# Load saved model
ckpt = torch.load("tiny_vla_drone_model.pt", map_location="cpu")
config = ModelConfig(**ckpt['model_config'])
model = TinyVLADroneModel(config)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

# Sample actions
actions = model.sample_actions(front_image_tensor, ["Fly forward"], temperature=0.5)
# actions: Tensor[1, 16, 4]  →  (vx, vy, vz, yaw) normalized to [-1, 1]
```

### Sanity Check

```python
dummy_dataset = UAVFlowShardDataset("wangxiangyu0814/UAV-Flow", file_idx=0, max_samples=20)
batch = next(iter(DataLoader(dummy_dataset, batch_size=4)))

# Expect:
# batch['front'].shape  → [4, 3, 224, 224]
# batch['actions'].shape → [4, 16, 4]
# batch['actions'].std() > 0.05  (non-zero actions)
```

---

## Saved Artifact

The final model is exported to `tiny_vla_drone_model.pt` and includes both weights and config:

```python
torch.save({
    'model_state_dict': model.state_dict(),
    'model_config': { ... }   # all ModelConfig fields
}, "tiny_vla_drone_model.pt")
```

---

## Key Design Decisions

- **Partial unfreezing**: Only the last 2 ViT blocks and the norm layer are trained; the language encoder stays fully frozen. This keeps the parameter count low and avoids overfitting on the ~108k total training samples.
- **LoRA fusion**: Low-rank adaptation (rank 4) in the fusion MLP allows efficient fine-tuning with minimal extra parameters.
- **Shard-by-shard loading**: Each 2,000-sample shard is loaded fresh to avoid memory blow-up on the full 54-shard dataset.
- **Variance floor**: The `relu(-logvar - 4)` penalty prevents the logvar from collapsing to a constant, which would make the model output near-zero variance and ignore the image/text inputs.

---

## Dependencies

| Package | Purpose |
|---|---|
| `timm` | ViT-DINO vision backbone |
| `transformers` | T5 language encoder & tokenizer |
| `loralib` | LoRA linear layers in fusion MLP |
| `datasets` | Streaming HuggingFace parquet shards |
| `torch` | Model, training, AMP (`autocast` + `GradScaler`) |
| `Pillow` | Image loading and letterboxing |
| `tqdm` | Progress bars |
| `matplotlib` | Training curve plots |
