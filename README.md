# Supplementary Materials for EMNLP 2026 Submission

This supplementary material provides the essential code for our anonymous EMNLP 2026 Submission. Please do not distribute it. Thanks for your reviewing. :)

## Overview

DReG-NP consists of several main stages:
1. **Distilled Score Collection**: Sample images using Stable Diffusion XL and evaluate them with Qwen2.5-VL to collect token-level semantic scores
2. **Reward Model Training**: Train a reward model to predict text-image alignment scores based on the collected data
3. **Projector Pretraining**: Pretrain a noise projector using VAE reconstruction loss
4. **Reward-Guided Training**: Conduct reinforcement learning on the noise projector with the trained reward model
5. **Validation**: Evaluate the trained projector using various metrics

## Quick Start

### Prerequisites

- Python 3.8+
- PyTorch with CUDA support
- Transformers library
- Diffusers library
- SafeTensors
- ImageReward (for evaluation)

### Usage

Execute the following scripts in order:

#### 1. Collect Scores for Training Data
```bash
bash offline_collect_scores.sh
```
This script:
- Samples images using Stable Diffusion XL with different random seeds
- Evaluates each image using Qwen2.5-VL to obtain token-level semantic scores
- Saves scores in `data/scores/prob_scores/` for reward model training

#### 2. Train Reward Model
```bash
bash train_reward_model.sh
```
This script:
- Loads the collected token-level scores
- Trains a neural network to predict text-image alignment scores
- Saves the trained model to `checkpoints/reward_model/best.safetensors`

#### 3. Pretrain Noise Projector
```bash
bash pretrain_normal_projector.sh
```
This script:
- Pretrains a noise projector using VAE reconstruction loss
- Learns to project noise in a way that preserves text-image alignment
- Saves the pretrained projector to `checkpoints/pretrained_projector/`

#### 4. Train Projector with Reward Model
```bash
bash train_projector_with_reward_model.sh
```
This script:
- Conducts the final RL process
- Uses the trained reward model to guide the optimization
- Saves the final trained projector to `checkpoints/final_projector/`

#### 5. Validate Results
```bash
bash validate_projector.sh
```
This script:
- Generates images using the trained noise projector
- Evaluates generated images using multiple metrics (Qwen, BERTScore, ImageReward)
- Saves results to `results/validation/`

## Project Structure

```
DReG-NP/
├── README.md                          # This file
├── offline_collect_scores.sh          # Step 1: Collect training scores
├── train_reward_model.sh              # Step 2: Train reward model
├── pretrain_normal_projector.sh       # Step 3: Pretrain projector
├── train_projector_with_reward_model.sh # Step 4: Train with reward guidance
├── validate_projector.sh              # Step 5: Evaluate results
├── collect_scores.py                  # Score collection implementation
├── train_reward_model.py              # Reward model training
├── pretrain_normal_projector.py       # Projector pretraining
├── train_projector_with_reward_model.py # Final training implementation
├── validate_projector.py                  # Validation and testing
├── models/                            # Model implementations
│   ├── NoiseProjector.py             # Main noise projector architecture
│   ├── NoiseRewardModel.py           # Reward model architecture
│   ├── VAE.py                        # VAE components
│   └── ...
├── utils/                             # Utility functions
│   ├── seed_dataset.py               # Dataset classes
│   ├── tool_utils.py                 # Helper functions
│   └── ...
├── eval_metrics/                      # Evaluation implementations
│   ├── eval_Qwen.py                  # Qwen-based evaluation
│   ├── eval_BERTScore.py             # BERTScore evaluation
│   └── eval_ImageReward.py           # ImageReward evaluation
├── judgement_with_scores/             # VLM evaluation logic
│   ├── qwen_image_processor.py        # VLM image processor
│   └── qwen_judgement.py              # the extraction logic for obtaining VLM's latents
└── data/                             # Demo data and results
    ├── prompts/                      # Input text prompts
    ├── scores/                       # Collected scores
    └── filtered_tokens.txt           # Token filtering configuration
```


## Models Used

The implementation relies on several pre-trained models:
- **Stable Diffusion XL**: `stabilityai/stable-diffusion-xl-base-1.0`
- **Qwen2.5-VL**: `Qwen/Qwen2.5-VL-7B-Instruct` (for evaluation)
- **DeBERTa**: `microsoft/deberta-xlarge` (for BERTScore)
- **ImageReward**: `ImageReward-v1.0` (for reward-based evaluation)
