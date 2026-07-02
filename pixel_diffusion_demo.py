"""Small pixel-image diffusion demos for teaching.

This script creates three lightweight artifacts:

1. a forward diffusion GIF,
2. a tiny learned diffusion model for cat-face pixel images,
3. a long-range-correlation toy example using paired dots.

The implementation is intentionally compact and CPU-friendly. It depends only
on numpy, matplotlib, Pillow, and PyTorch.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw


IMAGE_SIZE = 32
BETA_START = 1.0e-4
BETA_END = 0.12


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def set_reasonable_cpu_threads() -> None:
    thread_count = max(1, min(4, os.cpu_count() or 1))
    torch.set_num_threads(thread_count)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def tensor_to_pil(image: torch.Tensor | np.ndarray, scale: int = 8) -> Image.Image:
    """Convert an image in [-1, 1], where +1 means ink, to a pixelated PIL image."""
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().squeeze().numpy()
    image = np.clip(image, -1.0, 1.0)
    ink = (image + 1.0) / 2.0
    grayscale = ((1.0 - ink) * 255.0).astype(np.uint8)
    pil = Image.fromarray(grayscale, mode="L")
    if scale != 1:
        pil = pil.resize((pil.width * scale, pil.height * scale), Image.Resampling.NEAREST)
    return pil.convert("RGB")


def save_gif(frames: list[torch.Tensor | np.ndarray], path: Path, scale: int = 8, duration_ms: int = 90) -> None:
    pil_frames = [tensor_to_pil(frame, scale=scale) for frame in frames]
    pil_frames[0].save(
        path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )


def save_grid(images: torch.Tensor | np.ndarray, path: Path, ncols: int = 8, scale: int = 2, title: str | None = None) -> None:
    if isinstance(images, torch.Tensor):
        images = images.detach().cpu().squeeze(1).numpy()
    if images.ndim == 2:
        images = images[None, :, :]
    images = np.clip(images, -1.0, 1.0)
    n = images.shape[0]
    ncols = min(ncols, n)
    nrows = math.ceil(n / ncols)
    tile_inches = 0.38 * scale
    fig_w = max(3.2, ncols * tile_inches)
    fig_h = max(1.6, nrows * tile_inches + (0.25 if title else 0.0))
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.set_xticks([])
        ax.set_yticks([])
        if i >= n:
            ax.set_visible(False)
            continue
        ink = (images[i] + 1.0) / 2.0
        ax.imshow(1.0 - ink, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.7)
            spine.set_edgecolor("#8a8a8a")
    if title:
        fig.suptitle(title, fontsize=10)
        fig.tight_layout(pad=0.08, w_pad=0.08, h_pad=0.08, rect=(0.0, 0.0, 1.0, 0.94))
    else:
        fig.tight_layout(pad=0.08, w_pad=0.08, h_pad=0.08)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def draw_cat(size: int, rng: np.random.Generator) -> np.ndarray:
    """Create one simple cat-face pixel image as values in [-1, 1]."""
    image = Image.new("L", (size, size), color=255)
    draw = ImageDraw.Draw(image)
    dx = int(rng.integers(-1, 2))
    dy = int(rng.integers(-1, 2))
    line_width = int(rng.integers(1, 3))

    def p(x: int, y: int) -> tuple[int, int]:
        return x + dx, y + dy

    # Head outline with two ears. Coordinates are intentionally integer-valued
    # so the samples remain readable as 32x32 pixel art.
    outline = [
        p(8, 10),
        p(9, 4),
        p(14, 9),
        p(18, 9),
        p(23, 4),
        p(24, 10),
        p(27, 16),
        p(26, 22),
        p(22, 27),
        p(10, 27),
        p(6, 22),
        p(5, 16),
        p(8, 10),
    ]
    draw.line(outline, fill=0, width=line_width, joint="curve")

    # Eyes and whiskers. Keep the face sparse so it stays friendly at 32x32.
    eye_y = 16 + dy + int(rng.integers(-1, 2))
    for eye_x in (12 + dx, 20 + dx):
        draw.rectangle([eye_x, eye_y, eye_x + 1, eye_y + 2], fill=0)

    whisker_y = 22 + dy
    whisker_shift = int(rng.integers(-1, 2))
    draw.line([p(2, whisker_y - 1), p(11, whisker_y + whisker_shift - 1)], fill=0, width=1)
    draw.line([p(2, whisker_y + 2), p(11, whisker_y + whisker_shift + 1)], fill=0, width=1)
    draw.line([p(21, whisker_y + whisker_shift - 1), p(30, whisker_y - 1)], fill=0, width=1)
    draw.line([p(21, whisker_y + whisker_shift + 1), p(30, whisker_y + 2)], fill=0, width=1)

    arr = np.asarray(image).astype(np.float32) / 255.0
    ink = 1.0 - arr
    return (ink * 2.0 - 1.0).astype(np.float32)


def make_cat_dataset(n: int, size: int = IMAGE_SIZE, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    data = np.stack([draw_cat(size, rng) for _ in range(n)], axis=0)
    return torch.from_numpy(data[:, None, :, :])


def draw_paired_dots(
    size: int,
    rng: np.random.Generator,
    paired: bool = True,
    dot_size: int = 3,
    spacing: str = "far",
) -> np.ndarray:
    """Create two-dot images. In the paired case both dots share y."""
    image = np.full((size, size), -1.0, dtype=np.float32)
    y_left = int(rng.integers(4, size - 4))
    y_right = y_left if paired else int(rng.integers(4, size - 4))
    if spacing == "near":
        center_x = size // 2
        gap = 0
        x_left = center_x - dot_size - gap
        x_right = center_x + gap
    elif spacing == "far":
        x_left = size // 4 - dot_size // 2
        x_right = 3 * size // 4 - dot_size // 2
    else:
        raise ValueError(f"unknown spacing: {spacing}")
    image[y_left : y_left + dot_size, x_left : x_left + dot_size] = 1.0
    image[y_right : y_right + dot_size, x_right : x_right + dot_size] = 1.0
    return image


def dot_x_positions(size: int, dot_size: int = 3, spacing: str = "far") -> tuple[int, int]:
    if spacing == "near":
        center_x = size // 2
        gap = 0
        return center_x - dot_size - gap, center_x + gap
    if spacing == "far":
        return size // 4 - dot_size // 2, 3 * size // 4 - dot_size // 2
    raise ValueError(f"unknown spacing: {spacing}")


def make_dot_dataset(
    n: int,
    paired: bool,
    size: int = IMAGE_SIZE,
    seed: int = 1,
    spacing: str = "far",
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    data = np.stack([draw_paired_dots(size, rng, paired=paired, spacing=spacing) for _ in range(n)], axis=0)
    return torch.from_numpy(data[:, None, :, :])


def make_diffusion_schedule(
    steps: int,
    device: torch.device,
    beta_start: float = BETA_START,
    beta_end: float = BETA_END,
) -> dict[str, torch.Tensor]:
    betas = torch.linspace(beta_start, beta_end, steps, device=device)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return {
        "betas": betas,
        "alphas": alphas,
        "alpha_bars": alpha_bars,
        "sqrt_alpha_bars": torch.sqrt(alpha_bars),
        "sqrt_one_minus_alpha_bars": torch.sqrt(1.0 - alpha_bars),
    }


def extract(values: torch.Tensor, timesteps: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    return values[timesteps].view(image.shape[0], 1, 1, 1)


class TinyConvDenoiser(nn.Module):
    """A small local convolutional denoiser with explicit time conditioning."""

    def __init__(self, width: int = 32, depth: int = 4, use_coords: bool = False):
        super().__init__()
        self.use_coords = use_coords
        self.time_mlp = nn.Sequential(
            nn.Linear(1, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        input_channels = 3 if use_coords else 1
        self.input = nn.Conv2d(input_channels, width, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.GroupNorm(4, width),
                    nn.SiLU(),
                    nn.Conv2d(width, width, kernel_size=3, padding=1),
                )
                for _ in range(depth)
            ]
        )
        self.output = nn.Sequential(
            nn.GroupNorm(4, width),
            nn.SiLU(),
            nn.Conv2d(width, 1, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor, t_scaled: torch.Tensor) -> torch.Tensor:
        time_feature = self.time_mlp(t_scaled[:, None])[:, :, None, None]
        if self.use_coords:
            batch, _, height, width = x.shape
            yy = torch.linspace(-1.0, 1.0, height, device=x.device, dtype=x.dtype)
            xx = torch.linspace(-1.0, 1.0, width, device=x.device, dtype=x.dtype)
            yy = yy.view(1, 1, height, 1).expand(batch, 1, height, width)
            xx = xx.view(1, 1, 1, width).expand(batch, 1, height, width)
            x = torch.cat([x, xx, yy], dim=1)
        h = self.input(x) + time_feature
        for block in self.blocks:
            h = h + block(h)
        return torch.tanh(self.output(h))


def train_x0_denoiser(
    data: torch.Tensor,
    schedule: dict[str, torch.Tensor],
    train_steps: int,
    batch_size: int,
    width: int,
    depth: int,
    lr: float,
    seed: int,
    device: torch.device,
    use_coords: bool = False,
) -> tuple[TinyConvDenoiser, list[float]]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    data = data.to(device)
    model = TinyConvDenoiser(width=width, depth=depth, use_coords=use_coords).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.0e-4)
    losses: list[float] = []
    diffusion_steps = schedule["betas"].numel()

    model.train()
    for _ in range(train_steps):
        index = torch.randint(0, data.shape[0], (batch_size,), generator=generator, device=device)
        clean = data[index]
        t = torch.randint(0, diffusion_steps, (batch_size,), generator=generator, device=device)
        noise = torch.randn(clean.shape, generator=generator, device=device)
        noisy = extract(schedule["sqrt_alpha_bars"], t, clean) * clean
        noisy = noisy + extract(schedule["sqrt_one_minus_alpha_bars"], t, clean) * noise
        pred_clean = model(noisy, t.float() / max(1, diffusion_steps - 1))
        loss = F.mse_loss(pred_clean, clean)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

    return model, losses


def save_model_checkpoint(
    model: TinyConvDenoiser,
    path: Path,
    *,
    model_name: str,
    width: int,
    depth: int,
    use_coords: bool,
    diffusion_steps: int,
    training_steps: int,
    final_loss: float,
    seed: int,
) -> None:
    ensure_dir(path.parent)
    checkpoint = {
        "model_name": model_name,
        "model_state_dict": model.state_dict(),
        "model_config": {
            "width": width,
            "depth": depth,
            "use_coords": use_coords,
        },
        "image_size": IMAGE_SIZE,
        "diffusion_steps": diffusion_steps,
        "beta_start": BETA_START,
        "beta_end": BETA_END,
        "training_steps": training_steps,
        "final_loss": final_loss,
        "seed": seed,
    }
    torch.save(checkpoint, path)


def load_model_checkpoint(
    path: Path,
    device: torch.device | str = "cpu",
) -> tuple[TinyConvDenoiser, dict[str, torch.Tensor], dict[str, object]]:
    device = torch.device(device)
    checkpoint = torch.load(path, map_location=device)
    config = checkpoint["model_config"]
    model = TinyConvDenoiser(
        width=int(config["width"]),
        depth=int(config["depth"]),
        use_coords=bool(config["use_coords"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    schedule = make_diffusion_schedule(
        int(checkpoint["diffusion_steps"]),
        device=device,
        beta_start=float(checkpoint["beta_start"]),
        beta_end=float(checkpoint["beta_end"]),
    )
    return model, schedule, checkpoint


@torch.no_grad()
def sample_x0_model(
    model: TinyConvDenoiser,
    schedule: dict[str, torch.Tensor],
    n: int,
    size: int,
    seed: int,
    device: torch.device,
    keep_trajectory: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    generator = torch.Generator(device=device).manual_seed(seed)
    diffusion_steps = schedule["betas"].numel()
    x = torch.randn((n, 1, size, size), generator=generator, device=device)
    trajectory: list[torch.Tensor] = []

    model.eval()
    for step in reversed(range(diffusion_steps)):
        t = torch.full((n,), step, dtype=torch.long, device=device)
        pred_x0 = model(x, t.float() / max(1, diffusion_steps - 1)).clamp(-1.0, 1.0)
        if keep_trajectory and (step % max(1, diffusion_steps // 20) == 0 or step == diffusion_steps - 1):
            trajectory.append(pred_x0[:1].detach().cpu())
        if step == 0:
            x = pred_x0
            break

        sqrt_alpha_bar = extract(schedule["sqrt_alpha_bars"], t, x)
        sqrt_one_minus_alpha_bar = extract(schedule["sqrt_one_minus_alpha_bars"], t, x)
        eps = (x - sqrt_alpha_bar * pred_x0) / sqrt_one_minus_alpha_bar.clamp_min(1.0e-5)
        prev_alpha_bar = schedule["alpha_bars"][step - 1]
        x = torch.sqrt(prev_alpha_bar) * pred_x0
        x = x + torch.sqrt(1.0 - prev_alpha_bar) * eps

    return x.detach().cpu().clamp(-1.0, 1.0), trajectory


def make_forward_diffusion_frames(
    clean: torch.Tensor,
    schedule: dict[str, torch.Tensor],
    frame_count: int,
    seed: int,
) -> list[torch.Tensor]:
    generator = torch.Generator(device=clean.device).manual_seed(seed)
    timesteps = torch.linspace(0, schedule["betas"].numel() - 1, frame_count).long()
    frames = []
    base_noise = torch.randn(clean.shape, generator=generator, device=clean.device)
    for t in timesteps:
        noisy = schedule["sqrt_alpha_bars"][t] * clean
        noisy = noisy + schedule["sqrt_one_minus_alpha_bars"][t] * base_noise
        frames.append(noisy.squeeze(0).squeeze(0).detach().cpu().clamp(-1.0, 1.0))
    return frames


def save_loss_plot(losses: list[float], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    ax.plot(losses, lw=1.5)
    ax.set_xlabel("training step")
    ax.set_ylabel("MSE")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def estimate_dot_rows_for_spacing(
    images: torch.Tensor | np.ndarray,
    spacing: str,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(images, torch.Tensor):
        images = images.detach().cpu().squeeze(1).numpy()
    ink = (np.clip(images, -1.0, 1.0) + 1.0) / 2.0
    size = ink.shape[-1]
    x_left, x_right = dot_x_positions(size, spacing=spacing)
    left_band = ink[:, :, max(0, x_left - 2) : min(size, x_left + 5)]
    right_band = ink[:, :, max(0, x_right - 2) : min(size, x_right + 5)]
    left_rows = left_band.sum(axis=2).argmax(axis=1)
    right_rows = right_band.sum(axis=2).argmax(axis=1)
    return left_rows, right_rows


def alignment_rate(images: torch.Tensor | np.ndarray, tolerance: int = 1, spacing: str = "far") -> float:
    left_rows, right_rows = estimate_dot_rows_for_spacing(images, spacing=spacing)
    return float(np.mean(np.abs(left_rows - right_rows) <= tolerance))


def save_alignment_histogram(
    paired: torch.Tensor,
    unpaired: torch.Tensor,
    generated: torch.Tensor | None,
    path: Path,
    spacing: str = "far",
    title: str = "Row alignment",
) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for images, label, alpha in [
        (paired, "paired data", 0.75),
        (unpaired, "independent local baseline", 0.55),
        (generated, "local diffusion samples", 0.55),
    ]:
        if images is None:
            continue
        left, right = estimate_dot_rows_for_spacing(images, spacing=spacing)
        ax.hist(right - left, bins=np.arange(-28.5, 29.5, 1), density=True, alpha=alpha, label=label)
    ax.set_xlabel("right-dot row minus left-dot row")
    ax.set_ylabel("density")
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run_demo(args: argparse.Namespace) -> dict[str, object]:
    seed_everything(args.seed)
    set_reasonable_cpu_threads()
    output_dir = Path(args.output_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    ensure_dir(output_dir)
    ensure_dir(checkpoint_dir)
    device = torch.device("cpu")
    schedule = make_diffusion_schedule(args.diffusion_steps, device=device)

    started_at = time.time()
    metrics: dict[str, object] = {
        "image_size": IMAGE_SIZE,
        "diffusion_steps": args.diffusion_steps,
        "device": str(device),
        "seed": args.seed,
    }

    cat_data = make_cat_dataset(args.dataset_size, size=IMAGE_SIZE, seed=args.seed)
    save_grid(cat_data[:32], output_dir / "cat_training_examples.png", ncols=8, title="Cat training examples")
    forward_frames = make_forward_diffusion_frames(cat_data[:1].to(device), schedule, args.forward_frames, seed=args.seed + 10)
    save_gif(forward_frames, output_dir / "forward_diffusion.gif", scale=8, duration_ms=90)
    save_grid(np.stack([frame.numpy() for frame in forward_frames[:: max(1, len(forward_frames) // 8)]], axis=0), output_dir / "forward_diffusion_grid.png", ncols=8, title="Forward diffusion")

    cat_model, cat_losses = train_x0_denoiser(
        data=cat_data,
        schedule=schedule,
        train_steps=args.cat_steps,
        batch_size=args.batch_size,
        width=args.width,
        depth=args.depth,
        lr=args.lr,
        seed=args.seed + 20,
        device=device,
        use_coords=True,
    )
    cat_samples, cat_trajectory = sample_x0_model(
        cat_model,
        schedule,
        n=args.sample_count,
        size=IMAGE_SIZE,
        seed=args.seed + 30,
        device=device,
        keep_trajectory=True,
    )
    save_grid(cat_samples[:32], output_dir / "cat_generated_samples.png", ncols=8, title="Generated cat-face samples")
    if cat_trajectory:
        save_gif([frame.squeeze(0).squeeze(0) for frame in cat_trajectory], output_dir / "cat_reverse_diffusion.gif", scale=8, duration_ms=90)
    save_loss_plot(cat_losses, output_dir / "cat_training_loss.png", "Cat denoising loss")
    metrics["cat"] = {
        "training_steps": args.cat_steps,
        "final_loss": cat_losses[-1],
        "mean_last_50_loss": float(np.mean(cat_losses[-50:])),
    }
    save_model_checkpoint(
        cat_model,
        checkpoint_dir / "cat_denoiser.pt",
        model_name="cat_denoiser",
        width=args.width,
        depth=args.depth,
        use_coords=True,
        diffusion_steps=args.diffusion_steps,
        training_steps=args.cat_steps,
        final_loss=cat_losses[-1],
        seed=args.seed + 20,
    )

    near_paired_data = make_dot_dataset(args.dot_dataset_size, paired=True, size=IMAGE_SIZE, seed=args.seed + 90, spacing="near")
    near_local_baseline = make_dot_dataset(args.dot_dataset_size, paired=False, size=IMAGE_SIZE, seed=args.seed + 91, spacing="near")
    save_grid(
        near_paired_data[:32],
        output_dir / "near_paired_data_examples.png",
        ncols=8,
        title="Near same-y paired data",
    )
    save_grid(
        near_local_baseline[:32],
        output_dir / "near_independent_baseline_examples.png",
        ncols=8,
        title="Independent baseline: no same-y constraint",
    )
    save_grid(
        torch.cat([near_paired_data[:16], near_local_baseline[:16]], dim=0),
        output_dir / "near_paired_data_vs_independent_baseline.png",
        ncols=8,
        title="Rows 1-2: same-y data. Rows 3-4: independent baseline.",
    )

    near_pair_model, near_pair_losses = train_x0_denoiser(
        data=near_paired_data,
        schedule=schedule,
        train_steps=args.pair_steps,
        batch_size=args.batch_size,
        width=args.width,
        depth=args.local_depth,
        lr=args.lr,
        seed=args.seed + 110,
        device=device,
        use_coords=False,
    )
    near_pair_samples, _ = sample_x0_model(
        near_pair_model,
        schedule,
        n=args.sample_count,
        size=IMAGE_SIZE,
        seed=args.seed + 115,
        device=device,
        keep_trajectory=False,
    )
    save_grid(near_pair_samples[:32], output_dir / "near_paired_dots_local_diffusion_samples.png", ncols=8, title="Local denoiser samples: nearby dots")
    save_loss_plot(near_pair_losses, output_dir / "near_paired_dots_training_loss.png", "Near paired-dot denoising loss")
    save_alignment_histogram(
        near_paired_data[:512],
        near_local_baseline[:512],
        near_pair_samples,
        output_dir / "near_paired_dots_alignment_histogram.png",
        spacing="near",
        title="Nearby-dot row alignment",
    )
    metrics["near_range"] = {
        "paired_data_alignment_rate": alignment_rate(near_paired_data, spacing="near"),
        "independent_local_baseline_alignment_rate": alignment_rate(near_local_baseline, spacing="near"),
        "local_diffusion_sample_alignment_rate": alignment_rate(near_pair_samples, spacing="near"),
        "local_model_depth": args.local_depth,
        "local_model_training_steps": args.pair_steps,
        "local_model_final_loss": near_pair_losses[-1],
        "local_model_mean_last_50_loss": float(np.mean(near_pair_losses[-50:])),
    }
    save_model_checkpoint(
        near_pair_model,
        checkpoint_dir / "near_paired_dots_local_denoiser.pt",
        model_name="near_paired_dots_local_denoiser",
        width=args.width,
        depth=args.local_depth,
        use_coords=False,
        diffusion_steps=args.diffusion_steps,
        training_steps=args.pair_steps,
        final_loss=near_pair_losses[-1],
        seed=args.seed + 110,
    )

    paired_data = make_dot_dataset(args.dot_dataset_size, paired=True, size=IMAGE_SIZE, seed=args.seed + 100, spacing="far")
    local_baseline = make_dot_dataset(args.dot_dataset_size, paired=False, size=IMAGE_SIZE, seed=args.seed + 101, spacing="far")
    save_grid(
        paired_data[:32],
        output_dir / "paired_data_examples.png",
        ncols=8,
        title="Far same-y paired data",
    )
    save_grid(
        local_baseline[:32],
        output_dir / "independent_baseline_examples.png",
        ncols=8,
        title="Independent baseline: no same-y constraint",
    )
    save_grid(
        torch.cat([paired_data[:16], local_baseline[:16]], dim=0),
        output_dir / "paired_data_vs_independent_baseline.png",
        ncols=8,
        title="Rows 1-2: same-y data. Rows 3-4: independent baseline.",
    )

    pair_model, pair_losses = train_x0_denoiser(
        data=paired_data,
        schedule=schedule,
        train_steps=args.pair_steps,
        batch_size=args.batch_size,
        width=args.width,
        depth=args.local_depth,
        lr=args.lr,
        seed=args.seed + 120,
        device=device,
        use_coords=False,
    )
    pair_samples, _ = sample_x0_model(
        pair_model,
        schedule,
        n=args.sample_count,
        size=IMAGE_SIZE,
        seed=args.seed + 130,
        device=device,
        keep_trajectory=False,
    )
    save_grid(pair_samples[:32], output_dir / "paired_dots_local_diffusion_samples.png", ncols=8, title="Samples from local convolutional denoiser")
    save_loss_plot(pair_losses, output_dir / "paired_dots_training_loss.png", "Paired-dot denoising loss")
    save_alignment_histogram(
        paired_data[:512],
        local_baseline[:512],
        pair_samples,
        output_dir / "paired_dots_alignment_histogram.png",
        spacing="far",
        title="Far-dot row alignment",
    )
    metrics["long_range"] = {
        "paired_data_alignment_rate": alignment_rate(paired_data, spacing="far"),
        "independent_local_baseline_alignment_rate": alignment_rate(local_baseline, spacing="far"),
        "local_diffusion_sample_alignment_rate": alignment_rate(pair_samples, spacing="far"),
        "local_model_depth": args.local_depth,
        "local_model_training_steps": args.pair_steps,
        "local_model_final_loss": pair_losses[-1],
        "local_model_mean_last_50_loss": float(np.mean(pair_losses[-50:])),
    }
    save_model_checkpoint(
        pair_model,
        checkpoint_dir / "paired_dots_local_denoiser.pt",
        model_name="paired_dots_local_denoiser",
        width=args.width,
        depth=args.local_depth,
        use_coords=False,
        diffusion_steps=args.diffusion_steps,
        training_steps=args.pair_steps,
        final_loss=pair_losses[-1],
        seed=args.seed + 120,
    )

    metrics["elapsed_seconds"] = time.time() - started_at
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def run_from_checkpoints(args: argparse.Namespace) -> dict[str, object]:
    seed_everything(args.seed)
    set_reasonable_cpu_threads()
    output_dir = Path(args.output_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    ensure_dir(output_dir)
    device = torch.device("cpu")
    started_at = time.time()

    cat_model, cat_schedule, cat_checkpoint = load_model_checkpoint(
        checkpoint_dir / "cat_denoiser.pt",
        device=device,
    )
    near_pair_model, near_pair_schedule, near_pair_checkpoint = load_model_checkpoint(
        checkpoint_dir / "near_paired_dots_local_denoiser.pt",
        device=device,
    )
    pair_model, pair_schedule, pair_checkpoint = load_model_checkpoint(
        checkpoint_dir / "paired_dots_local_denoiser.pt",
        device=device,
    )

    cat_data = make_cat_dataset(args.dataset_size, size=IMAGE_SIZE, seed=args.seed)
    save_grid(cat_data[:32], output_dir / "cat_training_examples.png", ncols=8, title="Cat training examples")
    forward_frames = make_forward_diffusion_frames(cat_data[:1].to(device), cat_schedule, args.forward_frames, seed=args.seed + 10)
    save_gif(forward_frames, output_dir / "forward_diffusion.gif", scale=8, duration_ms=90)
    save_grid(
        np.stack([frame.numpy() for frame in forward_frames[:: max(1, len(forward_frames) // 8)]], axis=0),
        output_dir / "forward_diffusion_grid.png",
        ncols=8,
        title="Forward diffusion",
    )

    cat_samples, cat_trajectory = sample_x0_model(
        cat_model,
        cat_schedule,
        n=args.sample_count,
        size=IMAGE_SIZE,
        seed=args.seed + 30,
        device=device,
        keep_trajectory=True,
    )
    save_grid(cat_samples[:32], output_dir / "cat_generated_samples.png", ncols=8, title="Generated cat-face samples")
    if cat_trajectory:
        save_gif([frame.squeeze(0).squeeze(0) for frame in cat_trajectory], output_dir / "cat_reverse_diffusion.gif", scale=8, duration_ms=90)

    near_paired_data = make_dot_dataset(args.dot_dataset_size, paired=True, size=IMAGE_SIZE, seed=args.seed + 90, spacing="near")
    near_local_baseline = make_dot_dataset(args.dot_dataset_size, paired=False, size=IMAGE_SIZE, seed=args.seed + 91, spacing="near")
    save_grid(
        near_paired_data[:32],
        output_dir / "near_paired_data_examples.png",
        ncols=8,
        title="Near same-y paired data",
    )
    save_grid(
        near_local_baseline[:32],
        output_dir / "near_independent_baseline_examples.png",
        ncols=8,
        title="Independent baseline: no same-y constraint",
    )
    save_grid(
        torch.cat([near_paired_data[:16], near_local_baseline[:16]], dim=0),
        output_dir / "near_paired_data_vs_independent_baseline.png",
        ncols=8,
        title="Rows 1-2: same-y data. Rows 3-4: independent baseline.",
    )
    near_pair_samples, _ = sample_x0_model(
        near_pair_model,
        near_pair_schedule,
        n=args.sample_count,
        size=IMAGE_SIZE,
        seed=args.seed + 115,
        device=device,
        keep_trajectory=False,
    )
    save_grid(near_pair_samples[:32], output_dir / "near_paired_dots_local_diffusion_samples.png", ncols=8, title="Local denoiser samples: nearby dots")
    save_alignment_histogram(
        near_paired_data[:512],
        near_local_baseline[:512],
        near_pair_samples,
        output_dir / "near_paired_dots_alignment_histogram.png",
        spacing="near",
        title="Nearby-dot row alignment",
    )

    paired_data = make_dot_dataset(args.dot_dataset_size, paired=True, size=IMAGE_SIZE, seed=args.seed + 100, spacing="far")
    local_baseline = make_dot_dataset(args.dot_dataset_size, paired=False, size=IMAGE_SIZE, seed=args.seed + 101, spacing="far")
    save_grid(
        paired_data[:32],
        output_dir / "paired_data_examples.png",
        ncols=8,
        title="Far same-y paired data",
    )
    save_grid(
        local_baseline[:32],
        output_dir / "independent_baseline_examples.png",
        ncols=8,
        title="Independent baseline: no same-y constraint",
    )
    save_grid(
        torch.cat([paired_data[:16], local_baseline[:16]], dim=0),
        output_dir / "paired_data_vs_independent_baseline.png",
        ncols=8,
        title="Rows 1-2: same-y data. Rows 3-4: independent baseline.",
    )
    pair_samples, _ = sample_x0_model(
        pair_model,
        pair_schedule,
        n=args.sample_count,
        size=IMAGE_SIZE,
        seed=args.seed + 130,
        device=device,
        keep_trajectory=False,
    )
    save_grid(pair_samples[:32], output_dir / "paired_dots_local_diffusion_samples.png", ncols=8, title="Samples from local convolutional denoiser")
    save_alignment_histogram(
        paired_data[:512],
        local_baseline[:512],
        pair_samples,
        output_dir / "paired_dots_alignment_histogram.png",
        spacing="far",
        title="Far-dot row alignment",
    )

    metrics: dict[str, object] = {
        "mode": "checkpoint_sampling",
        "image_size": IMAGE_SIZE,
        "device": str(device),
        "seed": args.seed,
        "cat_checkpoint": {
            "path": str(checkpoint_dir / "cat_denoiser.pt"),
            "training_steps": cat_checkpoint["training_steps"],
            "final_loss": cat_checkpoint["final_loss"],
        },
        "long_range_checkpoint": {
            "path": str(checkpoint_dir / "paired_dots_local_denoiser.pt"),
            "training_steps": pair_checkpoint["training_steps"],
            "final_loss": pair_checkpoint["final_loss"],
        },
        "near_range_checkpoint": {
            "path": str(checkpoint_dir / "near_paired_dots_local_denoiser.pt"),
            "training_steps": near_pair_checkpoint["training_steps"],
            "final_loss": near_pair_checkpoint["final_loss"],
        },
        "near_range": {
            "paired_data_alignment_rate": alignment_rate(near_paired_data, spacing="near"),
            "independent_local_baseline_alignment_rate": alignment_rate(near_local_baseline, spacing="near"),
            "local_diffusion_sample_alignment_rate": alignment_rate(near_pair_samples, spacing="near"),
        },
        "long_range": {
            "paired_data_alignment_rate": alignment_rate(paired_data, spacing="far"),
            "independent_local_baseline_alignment_rate": alignment_rate(local_baseline, spacing="far"),
            "local_diffusion_sample_alignment_rate": alignment_rate(pair_samples, spacing="far"),
        },
        "elapsed_seconds": time.time() - started_at,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create small pixel diffusion demo artifacts.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for generated images and metrics.")
    parser.add_argument("--checkpoint-dir", default="checkpoints", help="Directory for pretrained model checkpoints.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dataset-size", type=int, default=512)
    parser.add_argument("--dot-dataset-size", type=int, default=1024)
    parser.add_argument("--diffusion-steps", type=int, default=48)
    parser.add_argument("--forward-frames", type=int, default=36)
    parser.add_argument("--cat-steps", type=int, default=700)
    parser.add_argument("--pair-steps", type=int, default=700)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--sample-count", type=int, default=64)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--local-depth", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train models and write checkpoints before generating artifacts. Without this flag, pretrained checkpoints are loaded.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use shorter training runs for a fast smoke test.",
    )
    args = parser.parse_args()
    if args.quick:
        args.dataset_size = min(args.dataset_size, 256)
        args.dot_dataset_size = min(args.dot_dataset_size, 512)
        args.diffusion_steps = min(args.diffusion_steps, 36)
        args.forward_frames = min(args.forward_frames, 28)
        args.cat_steps = min(args.cat_steps, 250)
        args.pair_steps = min(args.pair_steps, 250)
        args.sample_count = min(args.sample_count, 32)
        args.width = min(args.width, 24)
    return args


if __name__ == "__main__":
    parsed_args = parse_args()
    run_metrics = run_demo(parsed_args) if parsed_args.train else run_from_checkpoints(parsed_args)
    print(json.dumps(run_metrics, indent=2))
