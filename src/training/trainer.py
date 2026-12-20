"""Stage 1 (language-prior) and Stage 2 (image-adaptation) training loops.

Implements Sec. III-B and Sec. IV of Schwaiger et al. (2026), arXiv:2610.02974:
- Stage 1: Fit spherical k-means (K=16) on the 73 normalized concept embeddings, hold prototype
  directions mu_k frozen, and optimize (t_tilde, kappa_tilde) with Adam (lr=0.01) for 30 epochs
  of 2,000 iterations (batch size 64) under L_RIZZ (margin=0.5).
- Stage 2: Starting from language-prior init (with kappa_img or unadjusted kappa_text) or random
  init, unfreeze prototype directions mu_k and optimize for 30 epochs of 2,000 iterations
  (batch size 64, Adam lr=0.01, EMA beta=0.99, full FP32 precision).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import torch

from src.data.subsets import generate_minibatch_index_stream
from src.models.spherical_kmeans import SphericalKMeansResult, fit_spherical_kmeans
from src.models.vmf_head import EMATracker, VMFPrototypeEstimator
from src.training.losses import LRIZZPreferenceLoss


@dataclass
class Stage1TrainResult:
    model: VMFPrototypeEstimator
    kmeans_result: SphericalKMeansResult
    epoch_losses: list[float]
    kappa_history: list[float]
    elapsed_seconds: float


@dataclass
class Stage2TrainResult:
    eval_model: VMFPrototypeEstimator   # Final EMA shadow model (beta = 0.99)
    raw_model: VMFPrototypeEstimator    # Final non-EMA live model
    epoch_losses: list[float]
    kappa_history: list[float]
    initial_kappa: float
    final_ema_kappa: float
    elapsed_seconds: float
    total_steps: int = 0


def train_stage1_language_prior(
    concept_embeds: torch.Tensor,
    concept_a_idx: torch.Tensor,
    concept_b_idx: torch.Tensor,
    relation: torch.Tensor,
    num_prototypes: int = 16,
    kmeans_restarts: int = 32,
    kmeans_max_iter: int = 150,
    kmeans_seed: int = 42,
    lr: float = 0.01,
    batch_size: int = 64,
    epochs: int = 30,
    iterations_per_epoch: int = 2000,
    loss_margin: float = 0.5,
    init_kappa: float = 10.0,
    eps: float = 1e-6,
    seed: int = 42,
    device: str | torch.device = "cpu",
) -> Stage1TrainResult:
    """Fit spherical k-means directions and train language-prior utilities t_k and concentration kappa_text."""
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))

    dev = torch.device(device)
    e_all = concept_embeds.to(device=dev, dtype=torch.float32)
    kmeans_res = fit_spherical_kmeans(
        e_all,
        num_clusters=num_prototypes,
        num_restarts=kmeans_restarts,
        max_iter=kmeans_max_iter,
        seed=kmeans_seed,
    )

    estimator = VMFPrototypeEstimator(
        num_prototypes=num_prototypes,
        embed_dim=e_all.shape[-1],
        init_kappa=init_kappa,
        eps=eps,
        seed=seed,
    ).to(device=dev, dtype=torch.float32)

    estimator.set_prototypes(kmeans_res.centroids)
    estimator.set_prototypes_trainable(False)  # Frozen mu_k during language supervision (Sec. III-B)
    estimator.set_kappa_trainable(True)

    xa_all = e_all[concept_a_idx.to(device=dev, dtype=torch.long)]
    xb_all = e_all[concept_b_idx.to(device=dev, dtype=torch.long)]
    rel_all = relation.to(device=dev, dtype=torch.long)

    total_iters = int(epochs) * int(iterations_per_epoch)
    batch_stream = generate_minibatch_index_stream(
        num_samples=xa_all.shape[0],
        batch_size=batch_size,
        total_iterations=total_iters,
        seed=seed,
    ).to(device=dev)

    trainable_params = [p for p in estimator.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=float(lr))
    criterion = LRIZZPreferenceLoss(margin=loss_margin)

    epoch_losses: list[float] = []
    kappa_history: list[float] = []
    estimator.train()

    step_ptr = 0
    for _ in range(int(epochs)):
        running_loss_t = torch.zeros((), device=dev, dtype=torch.float32)
        for _ in range(int(iterations_per_epoch)):
            idx = batch_stream[step_ptr]
            step_ptr += 1

            optimizer.zero_grad(set_to_none=True)
            sa = estimator(xa_all[idx])
            sb = estimator(xb_all[idx])
            loss = criterion(sa, sb, rel_all[idx])
            loss.backward()
            optimizer.step()
            running_loss_t = running_loss_t + loss.detach()

        epoch_losses.append(float(running_loss_t.item()) / max(1, int(iterations_per_epoch)))
        kappa_history.append(float(estimator.kappa.detach().cpu().item()))

    estimator.eval()
    return Stage1TrainResult(
        model=estimator,
        kmeans_result=kmeans_res,
        epoch_losses=epoch_losses,
        kappa_history=kappa_history,
        elapsed_seconds=time.perf_counter() - t0,
    )


def build_stage2_initial_estimator(
    condition: str,
    seed: int,
    embed_dim: int = 512,
    num_prototypes: int = 16,
    language_prior_model: VMFPrototypeEstimator | None = None,
    transferred_kappa_img: float | None = None,
    random_init_kappa: float = 10.0,
    eps: float = 1e-6,
    kappa_trainable: bool = True,
) -> VMFPrototypeEstimator:
    """Create the initial Stage 2 model for a controlled experimental condition."""
    if condition == "lang_prior_transfer_on":
        if language_prior_model is None or transferred_kappa_img is None:
            raise ValueError("lang_prior_transfer_on requires language_prior_model and transferred_kappa_img")
        model = copy.deepcopy(language_prior_model)
        model.set_kappa(float(transferred_kappa_img))
    elif condition == "lang_prior_transfer_off":
        if language_prior_model is None:
            raise ValueError("lang_prior_transfer_off requires language_prior_model")
        model = copy.deepcopy(language_prior_model)
        # Deliberately retain unadjusted text-domain kappa_text
    elif condition == "random_init":
        model = VMFPrototypeEstimator(
            num_prototypes=num_prototypes,
            embed_dim=embed_dim,
            init_kappa=random_init_kappa,
            eps=eps,
            seed=int(seed) * 997 + 17,
        )
    else:
        raise ValueError(f"Unknown Stage 2 condition: {condition!r}")

    model.set_prototypes_trainable(True)
    model.set_kappa_trainable(bool(kappa_trainable))
    return model


def train_stage2_image_adaptation(
    initial_model: VMFPrototypeEstimator,
    x_a_subset: torch.Tensor,
    x_b_subset: torch.Tensor,
    relation_subset: torch.Tensor,
    minibatch_stream: torch.Tensor | None = None,
    lr: float = 0.01,
    epochs: int = 30,
    iterations_per_epoch: int = 2000,
    loss_margin: float = 0.5,
    ema_decay: float = 0.99,
    device: str | torch.device = "cpu",
    epoch_batches: list[list[torch.Tensor]] | None = None,
) -> Stage2TrainResult:
    """Fine-tune a vMF prototype estimator on cached WayFAST image-pair embeddings with EMA."""
    t0 = time.perf_counter()
    dev = torch.device(device)

    model = copy.deepcopy(initial_model).to(device=dev, dtype=torch.float32)
    initial_kappa = float(model.kappa.detach().cpu().item())

    ema = EMATracker(model, decay=ema_decay)
    xa = x_a_subset.to(device=dev, dtype=torch.float32)
    xb = x_b_subset.to(device=dev, dtype=torch.float32)
    rel = relation_subset.to(device=dev, dtype=torch.long)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=float(lr))
    criterion = LRIZZPreferenceLoss(margin=loss_margin)

    epoch_losses: list[float] = []
    kappa_history: list[float] = []
    model.train()

    total_steps = 0
    if epoch_batches is not None:
        dev_epoch_batches = [
            [chunk.to(device=dev, dtype=torch.long) for chunk in ep_chunks]
            for ep_chunks in epoch_batches
        ]
        for ep_chunks in dev_epoch_batches:
            running_loss_t = torch.zeros((), device=dev, dtype=torch.float32)
            for idx in ep_chunks:
                optimizer.zero_grad(set_to_none=True)
                sa = model(xa[idx])
                sb = model(xb[idx])
                loss = criterion(sa, sb, rel[idx])
                loss.backward()
                optimizer.step()
                ema.update(model)

                running_loss_t = running_loss_t + loss.detach()
                total_steps += 1

            epoch_losses.append(float(running_loss_t.item()) / max(1, len(ep_chunks)))
            kappa_history.append(float(ema.get_eval_model().kappa.detach().cpu().item()))
    elif minibatch_stream is not None:
        batches = minibatch_stream.to(device=dev, dtype=torch.long)
        expected_steps = int(epochs) * int(iterations_per_epoch)
        if batches.shape[0] < expected_steps:
            raise ValueError(f"minibatch_stream has {batches.shape[0]} steps, expected at least {expected_steps}")

        step_ptr = 0
        for _ in range(int(epochs)):
            running_loss_t = torch.zeros((), device=dev, dtype=torch.float32)
            for _ in range(int(iterations_per_epoch)):
                idx = batches[step_ptr]
                step_ptr += 1

                optimizer.zero_grad(set_to_none=True)
                sa = model(xa[idx])
                sb = model(xb[idx])
                loss = criterion(sa, sb, rel[idx])
                loss.backward()
                optimizer.step()
                ema.update(model)

                running_loss_t = running_loss_t + loss.detach()

            epoch_losses.append(float(running_loss_t.item()) / max(1, int(iterations_per_epoch)))
            kappa_history.append(float(ema.get_eval_model().kappa.detach().cpu().item()))
        total_steps = expected_steps
    else:
        raise ValueError("Either epoch_batches or minibatch_stream must be provided")

    model.eval()
    eval_model = ema.get_eval_model()
    final_ema_kappa = float(eval_model.kappa.detach().cpu().item())

    return Stage2TrainResult(
        eval_model=eval_model,
        raw_model=model,
        epoch_losses=epoch_losses,
        kappa_history=kappa_history,
        initial_kappa=initial_kappa,
        final_ema_kappa=final_ema_kappa,
        elapsed_seconds=time.perf_counter() - t0,
        total_steps=total_steps,
    )
