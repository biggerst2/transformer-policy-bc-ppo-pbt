# Transformer trading policy: behaviour cloning, PPO, population-based training, multi-GPU

## What it is

The Python training half of a trading-agent platform I built in late 2025. A web dashboard and a database (not included here) generated rule-based "expert" trajectories on stock and crypto bars; this package trains agents on them in three stages: behaviour cloning from the expert actions, PPO fine-tuning in a custom trading environment, and population-based training (PBT) that tunes the PPO hyperparameters while training runs. The PPO loop runs on several GPUs with PyTorch DistributedDataParallel.

It is an engineering build. I have no recorded result showing that a trained agent was profitable; see "What I ran and what happened".

## Architecture

### Transformer policy (`transformer_policy.py`)

`TransformerPolicy` is a hierarchical discrete policy with a shared encoder:

- input embedding `Linear(state_dim, d_model)` and a sinusoidal positional encoding (up to 1024 positions);
- `nn.TransformerEncoder`: 4 post-norm layers, 8 heads, feed-forward 1024, GELU, dropout 0.1, full (unmasked) self-attention; the last position's output is used;
- a shared MLP backbone `Linear(d_model, 1024) - LayerNorm - GELU - Dropout - Linear(1024, 512) - LayerNorm - GELU - Dropout`;
- four heads on the 512-dimensional core: action logits (3: hold, buy, sell), position-size logits (5 buckets), 2 risk parameters, and a scalar value for the critic. Action and size are sampled from independent categoricals and their log-probabilities summed.

With the default `d_model` 256 and the environment's 52-dimensional state the policy has about **3.97 M parameters** by arithmetic from the definitions: 3.17 M in the encoder (789,760 per layer, 12 d^2 + 13 d with feed-forward 4 d), 0.79 M in the backbone, 5.6 k in the heads. The orchestrator's default config scales it to `d_model` 1024, 16 heads, 8 layers and feed-forward 4096, about **113 M parameters**. `LightweightTransformerPolicy` (`d_model` 128, 4 heads, 2 layers, feed-forward 512) has about 0.61 M. `HybridTransformerMLP` combines a 3-layer temporal transformer with an MLP over static features (`static_dim -> 512 -> 256`) before shared action, size and value heads.

### Behaviour cloning

- `bc_pretrain.py`: collects trajectories from a simple RSI rule (buy below 30, sell above 70, else hold) in the trading environment and trains the whole transformer policy on those actions with cross-entropy on the action logits, AdamW (fused), keeping the best checkpoint.
- `train_rl_policy.py`: the earlier single-machine path. `BCPolicy` is an MLP `obs -> 256 -> 128 -> 64 -> 3` with ReLU and dropout 0.2, trained with per-sample weighted cross-entropy on expert trajectories loaded from the database (frame stack of 120 bars), then PPO from Stable-Baselines3 on a Gymnasium environment with a Sharpe-style reward bonus, a risk penalty (lambda 0.3) and reward clipping to [-3, 3]. Its config is sized for 8 GPUs: 50 M PPO timesteps, rollouts of 16,384 steps, batches of 32,768, gamma 0.997, GAE lambda 0.98, clip 0.15. Data split: 240 days train, 60 validation, 30 test with a 2-day embargo.

### PPO and multi-GPU training (`distributed_training.py`, `distributed_orchestrator.py`)

- One process per GPU via `torch.multiprocessing.spawn`, NCCL process group, the model wrapped in `DistributedDataParallel`, optional bfloat16 and TF32, and `torch.compile` (mode `max-autotune`).
- Each worker steps a batch of environments (256 per GPU by default) in threads, then runs a hand-written PPO update: GAE (gamma 0.99, lambda 0.95), normalised advantages, clipped surrogate (clip 0.2), value loss with weight 0.5, gradient clipping at 0.5, 4 to 6 PPO epochs per rollout.
- `distributed_orchestrator.py` runs the pipeline: GPU discovery and scaling (more environments and larger batches when it finds H100s), symbol auto-discovery, BC pretraining, then PPO epochs, with PBT on top and checkpoints per run.

### Population-based training (`pbt_scheduler.py`)

`PBTScheduler` keeps a population of hyperparameter sets sampled from a search space (learning rate 1e-5 to 1e-3, gamma 0.95 to 0.999, GAE lambda, clip 0.1 to 0.3, entropy and value coefficients, gradient-norm limit, batch size, rollout length). Every `exploit_interval` generations the bottom 20 % copy the hyperparameters and model state of a random top member (exploit) and then multiply each perturbable hyperparameter by 0.8 or 1.2 with probability 0.5, with clipping (explore). `AdaptivePBTScheduler` lengthens the exploit interval when the population's performance spread is high and shortens it when it is low.

### Environment and supporting code

- `trading_environment.py`: a multi-market environment (stocks on 5-minute bars, crypto on 1-minute bars, 70 % crypto by default) with a 52-dimensional state, fees of 2 bp (stocks) and 1 bp (crypto), 3 bp slippage, an ATR- or volatility-normalised PnL reward, a small reward for correct holds and a holding cost.
- `ensemble_policies.py`: five style-specialised MLP policies (trend, mean reversion, breakout, momentum, volatility) routed by a 5-regime softmax `RegimeDetector`.
- `data_augmentation.py` (time jitter, price scaling, noise, regime-based resampling), `robustness_testing.py` (simulated market and flash crashes, volatility spikes, low liquidity, trends, choppy ranges and gaps), `hyperparameter_search.py` (Optuna), `evaluation.py`, `model_versioning.py` (a small model registry with model cards), `advanced_rewards.py` (Sharpe, drawdown and consistency reward terms).
- Data loaders: `s3_data_loader.py` and `production_data_fetcher.py` (US stock minute aggregates from a vendor's S3 flat files, crypto klines from a public exchange API), `train_from_cache.py`. All credentials are read from environment variables.

## What I ran and what happened

I ran the BC and PPO pipeline on GPU machines; a pipeline run directory from November 2025 and several hundred saved BC policy checkpoints exist. Training metrics were written to the platform's database, which is not part of this repository, and I have no saved evaluation that shows a trained agent beating a buy-and-hold or no-trade baseline after fees on held-out data. I therefore make no performance claim. What this repository shows is the training system: the transformer policy, the BC to PPO pipeline, PBT and DDP.

Looking back, there are design issues that would have limited any result:

- the expert that BC imitates is a plain RSI threshold rule, so BC can at best copy a weak baseline;
- in the distributed path the BC-pretrained weights are not handed to the PPO workers, which build a fresh policy; in `train_rl_policy.py` the transfer into the Stable-Baselines3 policy is left as a TODO;
- the environment returns one 52-dimensional state per step, so the transformer sees a sequence of length one there and its attention does no temporal work;
- with the orchestrator's default population of 2 and a 20 % truncation, PBT never exploits (the bottom fraction rounds to zero members).

## Repository layout

```
transformer_policy.py        TransformerPolicy, LightweightTransformerPolicy, HybridTransformerMLP
bc_pretrain.py               behaviour cloning of the transformer policy
train_rl_policy.py           single-machine BC (MLP) + Stable-Baselines3 PPO pipeline
distributed_training.py      DDP multi-GPU PPO workers
distributed_orchestrator.py  BC -> PPO pipeline with PBT and GPU scaling
start_distributed.py         launcher
pbt_scheduler.py             PBT and adaptive PBT
trading_environment.py       multi-market trading environment
ensemble_policies.py         style-specialised policies with a regime router
robustness_testing.py, data_augmentation.py, hyperparameter_search.py, evaluation.py, advanced_rewards.py
model_versioning.py, supabase_logger.py, gpu_monitor.py, advanced_features.py, data_discovery.py
s3_data_loader.py, production_data_fetcher.py, train_from_cache.py, expert_strategies.py
```

## How to run

Python 3.10+, PyTorch with CUDA for the multi-GPU path; see `requirements.txt`.

```
python start_distributed.py            # BC -> PPO with PBT on all visible GPUs
python train_rl_policy.py              # single-machine BC + SB3 PPO
```

No data, checkpoints or trajectories are included. The stock data loader needs access to a market data vendor's flat files (licensed, obtained from the vendor); its keys are read from `POLYGON_S3_ACCESS_KEY`, `POLYGON_S3_SECRET_KEY`, `POLYGON_S3_ENDPOINT` and `POLYGON_S3_BUCKET`. The trajectory and logging code reads `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` for a Postgres backend with an `expert_trajectories` table; without it the loaders fall back to synthetic or cached data where the code allows.

## Limitations

- No validated trading result; see above.
- Parameter counts are arithmetic from the definitions, not read from checkpoints.
- The dashboard, database schema and server functions of the platform are not included.
