"""Standalone inference module for the final CoinRun Pure Neural World Model (Exp 8 2-step Student)."""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

DIFFICULTIES = ('easy', 'hard')
FRAME_SHAPE = (64, 64, 3)
ACTION_COUNT = 15
IDLE_ACTION = 4
DEFAULT_SIGMA_CTX = 0.02
DEFAULT_NUM_STEPS = 2
FIT_MODES = ('cover', 'stretch', 'pixel')


def select_device(name: str = 'auto') -> torch.device:
    """Select CUDA or CPU device with optimal inference settings."""
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(name)
    if device.type == 'cuda':
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')
    else:
        torch.set_num_threads(min(8, os.cpu_count() or 4))
    return device


def amp_dtype(device: torch.device) -> tuple[bool, torch.dtype]:
    """Use native BF16 on SM80+ and FP16 on older CUDA GPUs; FP32 on CPU."""
    if device.type != 'cuda':
        return False, torch.float32
    if torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def _num_groups(channels: int) -> int:
    for g in (16, 8, 4):
        if channels % g == 0:
            return g
    return 1


def prepare_image_rgb(source: Path | bytes | Image.Image, fit: str = 'cover') -> np.ndarray:
    """Convert any image input (path, raw bytes, or PIL Image) into a (64, 64, 3) uint8 RGB array."""
    if fit not in FIT_MODES:
        raise ValueError(f'Modo de ajuste inválido: {fit}. Usa uno de {FIT_MODES}.')
    if isinstance(source, Image.Image):
        img = source.copy()
    elif isinstance(source, (bytes, bytearray, memoryview)):
        img = Image.open(io.BytesIO(bytes(source)))
    else:
        img = Image.open(Path(source))

    with img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
            rgba = img.convert('RGBA')
            bg = Image.new('RGBA', rgba.size, (15, 23, 42, 255))
            img = Image.alpha_composite(bg, rgba).convert('RGB')
        else:
            img = img.convert('RGB')

        w, h = img.size
        target = FRAME_SHAPE[0]
        if fit == 'cover':
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            img = img.crop((left, top, left + side, top + side))
            resample = (
                Image.Resampling.NEAREST
                if side == target or (side > target and side % target == 0)
                else Image.Resampling.LANCZOS
            )
            img = img.resize((target, target), resample)
        elif fit == 'stretch':
            resample = Image.Resampling.NEAREST if (w, h) == (target, target) else Image.Resampling.LANCZOS
            img = img.resize((target, target), resample)
        else:
            img = img.resize((target, target), Image.Resampling.NEAREST)

        arr = np.asarray(img, dtype=np.uint8)
        if arr.shape != FRAME_SHAPE:
            raise ValueError(f'Forma inesperada tras redimensionar: {arr.shape}')
        return np.ascontiguousarray(arr)


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = x.float()[:, None] * freqs[None, :]
        return torch.cat((args.sin(), args.cos()), dim=-1)


class ConvGRU(nn.Module):
    def __init__(self, inputs: int, channels: int):
        super().__init__()
        self.channels = channels
        self.gates = nn.Conv2d(inputs + channels, 2 * channels, 3, padding=1)
        self.proposal = nn.Conv2d(inputs + channels, channels, 3, padding=1)

    def forward(self, features: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        reset, update = self.gates(torch.cat((features, memory), dim=1)).sigmoid().chunk(2, dim=1)
        candidate = self.proposal(torch.cat((features, reset * memory), dim=1)).tanh()
        return memory + update * (candidate - memory)


class ResBlock(nn.Module):
    """Residual block with AdaGN conditioning."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(_num_groups(in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(_num_groups(out_ch), out_ch, affine=False)
        self.cond_proj = nn.Linear(cond_dim, 2 * out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.cond_proj(F.silu(cond)).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return self.skip(x) + h


class SelfAttention2d(nn.Module):
    def __init__(self, channels: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(_num_groups(channels), channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).view(b, 3, self.heads, c // self.heads, h * w)
        q, k, v = qkv.unbind(dim=1)
        q = q.transpose(-1, -2)
        k = k.transpose(-1, -2)
        v = v.transpose(-1, -2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class MultiScaleThemeEncoder(nn.Module):
    """Pure neural multi-scale global biome/style encoder (computed once at start)."""

    def __init__(self, style_dim: int = 160):
        super().__init__()
        self.s32 = nn.Sequential(nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.GroupNorm(8, 32), nn.SiLU())
        self.s16 = nn.Sequential(nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU())
        self.s8 = nn.Sequential(nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.GroupNorm(8, 128), nn.SiLU())
        self.proj = nn.Sequential(nn.Linear(448, style_dim), nn.SiLU(), nn.Linear(style_dim, style_dim))

    def forward(self, frames_11: torch.Tensor) -> torch.Tensor:
        if frames_11.ndim == 4:
            frames_11 = frames_11[:, None]
        b, k = frames_11.shape[:2]
        x = frames_11.reshape(b * k, 3, 64, 64).contiguous(memory_format=torch.channels_last)
        h32 = self.s32(x)
        h16 = self.s16(h32)
        h8 = self.s8(h16)
        feats = torch.cat((
            h32.mean(dim=(-2, -1)), h32.amax(dim=(-2, -1)),
            h16.mean(dim=(-2, -1)), h16.amax(dim=(-2, -1)),
            h8.mean(dim=(-2, -1)), h8.amax(dim=(-2, -1)),
        ), dim=1)
        return self.proj(feats).reshape(b, k, -1).mean(dim=1)


class TripleScaleMemoryNet(nn.Module):
    """Triple-scale recurrent ConvGRU latent memory at 32x32, 16x16, and 8x8."""

    def __init__(self, c32: int = 64, c16: int = 128, c8: int = 192, action_count: int = ACTION_COUNT):
        super().__init__()
        self.c32 = c32
        self.c16 = c16
        self.c8 = c8
        self.action_emb = nn.Embedding(action_count, 16)
        self.enc32 = nn.Sequential(nn.Conv2d(3, c32, 4, stride=2, padding=1), nn.GroupNorm(8, c32), nn.SiLU())
        self.enc16 = nn.Sequential(nn.Conv2d(c32, c16, 4, stride=2, padding=1), nn.GroupNorm(8, c16), nn.SiLU())
        self.enc8 = nn.Sequential(nn.Conv2d(c16, c8, 4, stride=2, padding=1), nn.GroupNorm(8, c8), nn.SiLU())

        self.gru32 = ConvGRU(c32 + 16, c32)
        self.gru16 = ConvGRU(c16 + 16, c16)
        self.gru8 = ConvGRU(c8 + 16, c8)

    def forward_step(self, frame_11: torch.Tensor, action: torch.Tensor, m32: torch.Tensor, m16: torch.Tensor, m8: torch.Tensor):
        f32 = self.enc32(frame_11.contiguous(memory_format=torch.channels_last))
        f16 = self.enc16(f32)
        f8 = self.enc8(f16)
        act = self.action_emb(action)
        n32 = self.gru32(torch.cat((f32, act[:, :, None, None].expand(-1, -1, 32, 32)), dim=1), m32)
        n16 = self.gru16(torch.cat((f16, act[:, :, None, None].expand(-1, -1, 16, 16)), dim=1), m16)
        n8 = self.gru8(torch.cat((f8, act[:, :, None, None].expand(-1, -1, 8, 8)), dim=1), m8)
        return n32, n16, n8

    def roll_sequence(self, frames_11: torch.Tensor, actions: torch.Tensor):
        b, t = frames_11.shape[:2]
        x = frames_11.reshape(b * t, 3, 64, 64).contiguous(memory_format=torch.channels_last)
        f32 = self.enc32(x)
        f16 = self.enc16(f32)
        f8 = self.enc8(f16)
        f32 = f32.reshape(b, t, self.c32, 32, 32)
        f16 = f16.reshape(b, t, self.c16, 16, 16)
        f8 = f8.reshape(b, t, self.c8, 8, 8)

        act = self.action_emb(actions)[:, :, :, None, None]
        act32 = act.expand(-1, -1, -1, 32, 32)
        act16 = act.expand(-1, -1, -1, 16, 16)
        act8 = act.expand(-1, -1, -1, 8, 8)

        m32 = f32.new_zeros((b, self.c32, 32, 32))
        m16 = f16.new_zeros((b, self.c16, 16, 16))
        m8 = f8.new_zeros((b, self.c8, 8, 8))
        l32, l16, l8 = [], [], []
        for i in range(t):
            m32 = self.gru32(torch.cat((f32[:, i], act32[:, i]), dim=1), m32)
            m16 = self.gru16(torch.cat((f16[:, i], act16[:, i]), dim=1), m16)
            m8 = self.gru8(torch.cat((f8[:, i], act8[:, i]), dim=1), m8)
            l32.append(m32)
            l16.append(m16)
            l8.append(m8)
        return torch.stack(l32, dim=1), torch.stack(l16, dim=1), torch.stack(l8, dim=1)


class ActionOdometryGRU(nn.Module):
    """Pure neural recurrent integrator of discrete action embeddings."""

    def __init__(self, action_count: int = ACTION_COUNT, emb_dim: int = 32, odo_dim: int = 64):
        super().__init__()
        self.odo_dim = odo_dim
        self.emb = nn.Embedding(action_count, emb_dim)
        self.gru = nn.GRUCell(emb_dim, odo_dim)

    def forward_step(self, action: torch.Tensor, z_odo: torch.Tensor | None) -> torch.Tensor:
        e = self.emb(action)
        if z_odo is None:
            z_odo = e.new_zeros((e.shape[0], self.odo_dim))
        return self.gru(e, z_odo.to(dtype=e.dtype))

    def roll_sequence(self, actions: torch.Tensor) -> torch.Tensor:
        b, t = actions.shape
        z = None
        seq = []
        for i in range(t):
            z = self.forward_step(actions[:, i], z)
            seq.append(z)
        return torch.stack(seq, dim=1) if seq else self.emb.weight.new_zeros((b, 0, self.odo_dim))


class EpisodicSlotProjector(nn.Module):
    """Compress 8x8 latent ConvGRU memory into compact episodic tokens."""

    def __init__(self, c8: int = 192, tok_dim: int = 192, tokens_per_snap: int = 2):
        super().__init__()
        self.tokens_per_snap = tokens_per_snap
        self.tok_dim = tok_dim
        self.norm = nn.GroupNorm(_num_groups(c8), c8)
        self.stem = nn.Conv2d(c8, c8, 3, padding=1)
        self.attn_logits = nn.Conv2d(c8, tokens_per_snap, 1)
        self.val_proj = nn.Conv2d(c8, tok_dim, 1)
        self.role_emb = nn.Parameter(torch.randn(1, tokens_per_snap, tok_dim) * 0.02)
        self.out_norm = nn.LayerNorm(tok_dim)
        self.out_mlp = nn.Sequential(
            nn.Linear(tok_dim, tok_dim),
            nn.SiLU(),
            nn.Linear(tok_dim, tok_dim),
        )

    def forward(self, mem8: torch.Tensor) -> torch.Tensor:
        b = mem8.shape[0]
        h = F.silu(self.stem(F.silu(self.norm(mem8))))
        attn = F.softmax(self.attn_logits(h).reshape(b, self.tokens_per_snap, -1), dim=-1)
        vals = self.val_proj(h).reshape(b, self.tok_dim, -1).transpose(1, 2)
        toks = torch.bmm(attn, vals) + self.role_emb.to(dtype=h.dtype)
        return self.out_mlp(self.out_norm(toks))


class EpisodicSlotProjector16(nn.Module):
    """Project 16x16 ConvGRU memory into residual episodic tokens."""

    def __init__(self, c16: int = 128, tok_dim: int = 192, tokens_per_snap: int = 2):
        super().__init__()
        self.tokens_per_snap = tokens_per_snap
        self.tok_dim = tok_dim
        self.norm = nn.GroupNorm(_num_groups(c16), c16)
        self.stem = nn.Conv2d(c16, c16, 3, padding=1)
        self.attn_logits = nn.Conv2d(c16, tokens_per_snap, 1)
        self.val_proj = nn.Conv2d(c16, tok_dim, 1)
        self.role_emb = nn.Parameter(torch.randn(1, tokens_per_snap, tok_dim) * 0.02)
        self.out_norm = nn.LayerNorm(tok_dim)
        self.out_proj = nn.Linear(tok_dim, tok_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, mem16: torch.Tensor) -> torch.Tensor:
        b = mem16.shape[0]
        h = F.silu(self.stem(F.silu(self.norm(mem16))))
        attn = F.softmax(self.attn_logits(h).reshape(b, self.tokens_per_snap, -1), dim=-1)
        vals = self.val_proj(h).reshape(b, self.tok_dim, -1).transpose(1, 2)
        toks = torch.bmm(attn, vals) + self.role_emb.to(dtype=h.dtype)
        return self.out_proj(self.out_norm(toks))


class RelativeEpisodicBias(nn.Module):
    """Relative action-odometry & log-age key modulation."""

    def __init__(self, odo_dim: int = 64, out_dim: int = 224, age_dim: int = 32, hidden: int = 64):
        super().__init__()
        self.age_sin = SinusoidalEmbedding(age_dim)
        self.in_proj = nn.Linear(odo_dim + age_dim, hidden)
        self.out_proj = nn.Linear(hidden, out_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, rel_odo: torch.Tensor, rel_age: torch.Tensor) -> torch.Tensor:
        b, l = rel_age.shape
        age_emb = self.age_sin(torch.log1p(rel_age.float().clamp_min(0)).reshape(-1)).reshape(b, l, -1)
        feat = torch.cat((rel_odo.to(dtype=age_emb.dtype), age_emb), dim=-1)
        return self.out_proj(F.silu(self.in_proj(feat)))


class ZeroInitRelCrossAttn2d(nn.Module):
    """2D spatial features cross-attending over latent episodic memory with relative bias."""

    def __init__(self, channels: int, tok_dim: int = 192, odo_dim: int = 64, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.head_dim = channels // heads
        self.norm = nn.GroupNorm(_num_groups(channels), channels)
        self.q_proj = nn.Conv2d(channels, channels, 1)
        self.kv_norm = nn.LayerNorm(tok_dim)
        self.kv_proj = nn.Linear(tok_dim, channels * 2, bias=False)
        self.out_proj = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.rel_bias = RelativeEpisodicBias(odo_dim=odo_dim, out_dim=channels)

    def forward(
        self,
        x: torch.Tensor,
        epi_bank: torch.Tensor | None,
        epi_mask: torch.Tensor | None = None,
        rel_odo: torch.Tensor | None = None,
        rel_age: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if epi_bank is None or epi_bank.shape[1] == 0:
            return x
        b, c, h, w = x.shape
        l = epi_bank.shape[1]
        has_any = None
        attn_mask = None
        if epi_mask is not None:
            has_any = epi_mask.any(dim=1, keepdim=True)
            safe_mask = epi_mask.clone()
            safe_mask[:, :1] = safe_mask[:, :1] | (~has_any)
            attn_mask = safe_mask[:, None, None, :]

        q = self.q_proj(self.norm(x)).reshape(b, self.heads, self.head_dim, h * w).permute(0, 1, 3, 2)
        kv = self.kv_proj(self.kv_norm(epi_bank.to(dtype=x.dtype)))
        k, v = kv.reshape(b, l, 2, self.heads, self.head_dim).unbind(dim=2)
        if rel_odo is not None and rel_age is not None:
            k_rel = self.rel_bias(rel_odo, rel_age).to(dtype=k.dtype).reshape(b, l, self.heads, self.head_dim)
            k = k + k_rel
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = self.out_proj(attn.permute(0, 1, 3, 2).reshape(b, c, h, w))
        if has_any is not None:
            out = out * has_any[:, :, None, None].to(dtype=out.dtype)
        return x + out


class StudentUNet(nn.Module):
    """64x64 EDM U-Net with triple-scale ConvGRU conditioning and episodic cross-attention."""

    def __init__(
        self,
        ctx_frames: int = 6,
        c32: int = 64,
        c16: int = 128,
        c8: int = 192,
        style_dim: int = 160,
        tok_dim: int = 192,
        odo_dim: int = 64,
        action_count: int = ACTION_COUNT,
        ch: tuple[int, int, int, int] = (64, 128, 224, 288),
        cond_dim: int = 320,
    ):
        super().__init__()
        in_channels = 3 + 3 * ctx_frames
        self.sigma_emb = nn.Sequential(SinusoidalEmbedding(64), nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128))
        self.ctx_noise_emb = nn.Sequential(SinusoidalEmbedding(32), nn.Linear(32, 64), nn.SiLU())
        self.act_emb = nn.Embedding(action_count, 32)
        self.diff_emb = nn.Embedding(2, 16)
        self.cond_mlp = nn.Sequential(nn.Linear(400 + style_dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))

        self.in_conv = nn.Conv2d(in_channels, ch[0], 3, padding=1)

        self.down0_b1 = ResBlock(ch[0], ch[0], cond_dim)
        self.downsample0 = nn.Conv2d(ch[0], ch[1], 3, stride=2, padding=1)

        self.down1_b1 = ResBlock(ch[1], ch[1], cond_dim)
        self.down1_mem = ResBlock(ch[1] + c32, ch[1], cond_dim)
        self.downsample1 = nn.Conv2d(ch[1], ch[2], 3, stride=2, padding=1)

        self.down2_b1 = ResBlock(ch[2], ch[2], cond_dim)
        self.down2_attn = SelfAttention2d(ch[2], heads=4)
        self.down2_mem = ResBlock(ch[2] + c16, ch[2], cond_dim)
        self.downsample2 = nn.Conv2d(ch[2], ch[3], 3, stride=2, padding=1)

        self.mid_in = ResBlock(ch[3] + c8, ch[3], cond_dim)
        self.mid_attn = SelfAttention2d(ch[3], heads=4)
        self.mid_out = ResBlock(ch[3], ch[3], cond_dim)

        self.up2_conv = nn.Conv2d(ch[3], ch[2], 3, padding=1)
        self.up2_b1 = ResBlock(ch[2] + ch[2], ch[2], cond_dim)
        self.up2_attn = SelfAttention2d(ch[2], heads=4)
        self.up2_b2 = ResBlock(ch[2], ch[2], cond_dim)

        self.up1_conv = nn.Conv2d(ch[2], ch[1], 3, padding=1)
        self.up1_b1 = ResBlock(ch[1] + ch[1], ch[1], cond_dim)
        self.up1_b2 = ResBlock(ch[1], ch[1], cond_dim)

        self.up0_conv = nn.Conv2d(ch[1], ch[0], 3, padding=1)
        self.up0_b1 = ResBlock(ch[0] + ch[0], ch[0], cond_dim)

        self.out_norm = nn.GroupNorm(_num_groups(ch[0]), ch[0])
        self.out_conv = nn.Conv2d(ch[0], 3, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

        self.df_ctx_proj = nn.Linear(64 * ctx_frames, 64)
        nn.init.zeros_(self.df_ctx_proj.weight)
        nn.init.zeros_(self.df_ctx_proj.bias)

        self.down2_epi = ZeroInitRelCrossAttn2d(ch[2], tok_dim=tok_dim, odo_dim=odo_dim, heads=4)
        self.mid_epi = ZeroInitRelCrossAttn2d(ch[3], tok_dim=tok_dim, odo_dim=odo_dim, heads=4)
        self.up2_epi = ZeroInitRelCrossAttn2d(ch[2], tok_dim=tok_dim, odo_dim=odo_dim, heads=4)

    def forward(
        self,
        x_in,
        c_noise,
        ctx_frames,
        ctx_actions,
        action,
        mode,
        mem32,
        mem16,
        mem8,
        z_theme,
        sigma_ctx,
        epi_bank=None,
        epi_mask=None,
        rel_odo=None,
        rel_age=None,
    ):
        b = x_in.shape[0]
        all_actions = torch.cat((ctx_actions, action[:, None]), dim=1)
        act_feat = self.act_emb(all_actions).reshape(b, -1)
        if sigma_ctx.ndim == 1:
            ctx_noise_feat = self.ctx_noise_emb(sigma_ctx * 4.0)
        else:
            seq = self.ctx_noise_emb((sigma_ctx * 4.0).reshape(-1)).reshape(b, sigma_ctx.shape[1], 64)
            dev = seq - seq.mean(dim=1, keepdim=True)
            ctx_noise_feat = seq.mean(dim=1) + self.df_ctx_proj(dev.reshape(b, -1))

        cond = self.cond_mlp(torch.cat((
            self.sigma_emb(c_noise),
            ctx_noise_feat,
            act_feat,
            self.diff_emb(mode),
            z_theme.to(x_in.dtype),
        ), dim=1))

        inp = torch.cat((x_in, ctx_frames.reshape(b, -1, 64, 64)), dim=1).contiguous(memory_format=torch.channels_last)
        h0 = self.down0_b1(self.in_conv(inp), cond)
        h1 = self.down1_b1(self.downsample0(h0), cond)
        h1 = self.down1_mem(torch.cat((h1, mem32), dim=1), cond)
        h2 = self.down2_attn(self.down2_b1(self.downsample1(h1), cond))
        h2 = self.down2_mem(torch.cat((h2, mem16), dim=1), cond)
        h2 = self.down2_epi(h2, epi_bank, epi_mask, rel_odo, rel_age)
        h3 = self.downsample2(h2)

        m = self.mid_in(torch.cat((h3, mem8), dim=1), cond)
        m = self.mid_out(self.mid_attn(m), cond)
        m = self.mid_epi(m, epi_bank, epi_mask, rel_odo, rel_age)

        u2 = self.up2_conv(F.interpolate(m, scale_factor=2, mode='nearest'))
        u2 = self.up2_b2(self.up2_attn(self.up2_b1(torch.cat((u2, h2), dim=1), cond)), cond)
        u2 = self.up2_epi(u2, epi_bank, epi_mask, rel_odo, rel_age)

        u1 = self.up1_conv(F.interpolate(u2, scale_factor=2, mode='nearest'))
        u1 = self.up1_b2(self.up1_b1(torch.cat((u1, h1), dim=1), cond), cond)

        u0 = self.up0_conv(F.interpolate(u1, scale_factor=2, mode='nearest'))
        u0 = self.up0_b1(torch.cat((u0, h0), dim=1), cond)

        return self.out_conv(F.silu(self.out_norm(u0)))


@dataclass
class WorldModelState:
    frames: torch.Tensor
    actions: torch.Tensor
    mem32: torch.Tensor
    mem16: torch.Tensor
    mem8: torch.Tensor
    z_theme: torch.Tensor
    z_odo: torch.Tensor
    epi_bank: torch.Tensor
    epi_mask: torch.Tensor
    epi_odo: torch.Tensor
    epi_steps: torch.Tensor
    step_idx: int = 0
    snap_count: int = 0


class WorldModelStudent(nn.Module):
    """Exp 8 Student: Fast 2-step trajectory-distilled Pure Neural World Model (19.50M params)."""

    SIGMA_DATA = 0.5
    CTX_LEN = 6
    EPI_STRIDE = 4
    TOKENS_PER_SNAP = 2
    MAX_SNAPS = 64
    PIN_SNAPS = 8
    TOK_DIM = 192
    ODO_DIM = 64

    def __init__(self, c32: int = 64, c16: int = 128, c8: int = 192, style_dim: int = 160):
        super().__init__()
        self.theme_encoder = MultiScaleThemeEncoder(style_dim=style_dim)
        self.memory_net = TripleScaleMemoryNet(c32=c32, c16=c16, c8=c8)
        self.epi_proj = EpisodicSlotProjector(c8=c8, tok_dim=self.TOK_DIM, tokens_per_snap=self.TOKENS_PER_SNAP)
        self.epi_proj16 = EpisodicSlotProjector16(c16=c16, tok_dim=self.TOK_DIM, tokens_per_snap=self.TOKENS_PER_SNAP)
        self.odo_gru = ActionOdometryGRU(action_count=ACTION_COUNT, emb_dim=32, odo_dim=self.ODO_DIM)
        self.unet = StudentUNet(
            ctx_frames=self.CTX_LEN,
            c32=c32,
            c16=c16,
            c8=c8,
            style_dim=style_dim,
            tok_dim=self.TOK_DIM,
            odo_dim=self.ODO_DIM,
        )

    def project_slots(self, m8: torch.Tensor, m16: torch.Tensor) -> torch.Tensor:
        t8 = self.epi_proj(m8)
        return t8 + self.epi_proj16(m16).to(dtype=t8.dtype)

    def _push_snap(
        self,
        bank: torch.Tensor,
        mask: torch.Tensor,
        epi_odo: torch.Tensor,
        epi_steps: torch.Tensor,
        snap_count: int,
        m8: torch.Tensor,
        m16: torch.Tensor,
        z_odo: torch.Tensor,
        step_idx: int,
    ):
        toks = self.project_slots(m8, m16).to(dtype=bank.dtype)
        k = self.TOKENS_PER_SNAP
        odo_tok = z_odo[:, None, :].to(dtype=epi_odo.dtype).expand(-1, k, -1)
        step_tok = torch.full((m8.shape[0], k), int(step_idx), device=epi_steps.device, dtype=epi_steps.dtype)
        if snap_count < self.MAX_SNAPS:
            pos = snap_count * k
            new_bank = bank.clone()
            new_mask = mask.clone()
            new_odo = epi_odo.clone()
            new_steps = epi_steps.clone()
            new_bank[:, pos:pos + k] = toks
            new_mask[:, pos:pos + k] = True
            new_odo[:, pos:pos + k] = odo_tok
            new_steps[:, pos:pos + k] = step_tok
            return new_bank, new_mask, new_odo, new_steps, snap_count + 1
        pin = self.PIN_SNAPS * k
        new_bank = torch.cat((bank[:, :pin], bank[:, pin + k:], toks), dim=1)
        new_mask = torch.cat(
            (mask[:, :pin], mask[:, pin + k:], torch.ones((m8.shape[0], k), device=mask.device, dtype=torch.bool)),
            dim=1,
        )
        new_odo = torch.cat((epi_odo[:, :pin], epi_odo[:, pin + k:], odo_tok), dim=1)
        new_steps = torch.cat((epi_steps[:, :pin], epi_steps[:, pin + k:], step_tok), dim=1)
        return new_bank, new_mask, new_odo, new_steps, snap_count + 1

    def denoise(self, noisy, sigma, ctx_frames, ctx_actions, action, mode, memory, sigma_ctx=None):
        mem32, mem16, mem8, z_theme, epi_bank, epi_mask, rel_odo, rel_age = memory
        if sigma_ctx is None:
            sigma_ctx = noisy.new_zeros((len(noisy),))
        sd = self.SIGMA_DATA
        s = sigma.float()
        s_4d = s[:, None, None, None]
        c_skip = (sd * sd) / (s_4d * s_4d + sd * sd)
        c_out = s_4d * sd / (s_4d * s_4d + sd * sd).sqrt()
        c_in = 1.0 / (s_4d * s_4d + sd * sd).sqrt()
        c_noise = 0.25 * s.clamp_min(1e-6).log()
        unet_out = self.unet(
            (c_in * noisy).to(ctx_frames.dtype),
            c_noise,
            ctx_frames,
            ctx_actions,
            action,
            mode,
            mem32,
            mem16,
            mem8,
            z_theme,
            sigma_ctx,
            epi_bank=epi_bank,
            epi_mask=epi_mask,
            rel_odo=rel_odo,
            rel_age=rel_age,
        )
        return c_skip * noisy.float() + c_out * unet_out.float()

    def sample_next(
        self,
        ctx_frames,
        ctx_actions,
        action,
        mode,
        memory,
        num_steps: int = DEFAULT_NUM_STEPS,
        sigma_max: float = 5.0,
        sigma_min: float = 0.002,
        rho: float = 7.0,
        sigma_ctx: float = DEFAULT_SIGMA_CTX,
        order: int = 1,
        seed: int = 1337,
    ):
        b = ctx_frames.shape[0]
        device = ctx_frames.device
        gen = torch.Generator(device=device).manual_seed(seed)
        if num_steps == 2 and order == 1:
            x = torch.randn((b, 3, 64, 64), generator=gen, device=device, dtype=torch.float32) * float(sigma_max)
            ctx_noise = torch.full((b,), float(sigma_ctx), device=device, dtype=torch.float32)
            s0 = torch.full((b,), float(sigma_max), device=device, dtype=torch.float32)
            d0 = self.denoise(x, s0, ctx_frames, ctx_actions, action, mode, memory, ctx_noise)
            s_mid = 0.35
            x1 = x + (s_mid - float(sigma_max)) * ((x - d0) / float(sigma_max))
            d1 = self.denoise(
                x1,
                torch.full((b,), s_mid, device=device, dtype=torch.float32),
                ctx_frames,
                ctx_actions,
                action,
                mode,
                memory,
                ctx_noise,
            )
            return d1.clamp(-1.0, 1.0)

        ramp = torch.linspace(0.0, 1.0, num_steps, device=device, dtype=torch.float32)
        sigmas = ((sigma_max ** (1.0 / rho)) + ramp * ((sigma_min ** (1.0 / rho)) - (sigma_max ** (1.0 / rho)))) ** rho
        sigmas = torch.cat((sigmas, sigmas.new_zeros((1,))))
        x = torch.randn((b, 3, 64, 64), generator=gen, device=device, dtype=torch.float32) * sigmas[0]
        ctx_noise = torch.full((b,), float(sigma_ctx), device=device, dtype=torch.float32)
        for i in range(num_steps):
            s_cur = sigmas[i].expand(b)
            s_next = sigmas[i + 1]
            denoised = self.denoise(x, s_cur, ctx_frames, ctx_actions, action, mode, memory, ctx_noise)
            d_cur = (x - denoised) / s_cur[:, None, None, None]
            x_next = x + (s_next - sigmas[i]) * d_cur
            if order == 2 and s_next > 0:
                denoised_2 = self.denoise(x_next, s_next.expand(b), ctx_frames, ctx_actions, action, mode, memory, ctx_noise)
                d_prime = (x_next - denoised_2) / s_next
                x = x + (s_next - sigmas[i]) * 0.5 * (d_cur + d_prime)
            else:
                x = x_next
        return x.clamp(-1.0, 1.0)

    def start(self, context_01: torch.Tensor, context_actions: torch.Tensor, mode: torch.Tensor):
        ctx_11 = context_01 * 2.0 - 1.0
        z_theme = self.theme_encoder(ctx_11[:, :4])
        m32, m16, m8 = self.memory_net.roll_sequence(ctx_11[:, :-1], context_actions)
        z_odo_seq = self.odo_gru.roll_sequence(context_actions)
        b = ctx_11.shape[0]
        max_slots = self.MAX_SNAPS * self.TOKENS_PER_SNAP
        epi_bank = m8.new_zeros((b, max_slots, self.TOK_DIM))
        epi_mask = torch.zeros((b, max_slots), device=m8.device, dtype=torch.bool)
        epi_odo = z_odo_seq.new_zeros((b, max_slots, self.ODO_DIM))
        epi_steps = torch.zeros((b, max_slots), device=m8.device, dtype=torch.int32)
        snap_count = 0
        for idx in range(0, m8.shape[1], self.EPI_STRIDE):
            epi_bank, epi_mask, epi_odo, epi_steps, snap_count = self._push_snap(
                epi_bank, epi_mask, epi_odo, epi_steps, snap_count,
                m8[:, idx], m16[:, idx], z_odo_seq[:, idx], idx,
            )
        state = WorldModelState(
            frames=ctx_11[:, -self.CTX_LEN:],
            actions=context_actions[:, -(self.CTX_LEN - 1):],
            mem32=m32[:, -1],
            mem16=m16[:, -1],
            mem8=m8[:, -1],
            z_theme=z_theme,
            z_odo=z_odo_seq[:, -1],
            epi_bank=epi_bank,
            epi_mask=epi_mask,
            epi_odo=epi_odo,
            epi_steps=epi_steps,
            step_idx=max(0, m8.shape[1] - 1),
            snap_count=snap_count,
        )
        return context_01[:, -1], state

    def advance(
        self,
        frame_01,
        action,
        mode,
        state: WorldModelState,
        num_steps: int = DEFAULT_NUM_STEPS,
        sigma_ctx: float = DEFAULT_SIGMA_CTX,
        order: int = 1,
    ):
        curr_11 = frame_01 * 2.0 - 1.0 if frame_01 is not None else state.frames[:, -1]
        m32, m16, m8 = self.memory_net.forward_step(curr_11, action, state.mem32, state.mem16, state.mem8)
        z_odo = self.odo_gru.forward_step(action, state.z_odo)
        next_step = state.step_idx + 1
        epi_bank, epi_mask, epi_odo, epi_steps, snap_count = (
            state.epi_bank, state.epi_mask, state.epi_odo, state.epi_steps, state.snap_count
        )
        if next_step % self.EPI_STRIDE == 0:
            epi_bank, epi_mask, epi_odo, epi_steps, snap_count = self._push_snap(
                epi_bank, epi_mask, epi_odo, epi_steps, snap_count, m8, m16, z_odo, next_step
            )
        used = min(snap_count, self.MAX_SNAPS) * self.TOKENS_PER_SNAP
        if used > 0:
            active_bank = epi_bank[:, :used]
            rel_odo = z_odo[:, None, :] - epi_odo[:, :used]
            rel_age = (next_step - epi_steps[:, :used]).clamp_min(0)
        else:
            active_bank = epi_bank[:, :0]
            rel_odo = None
            rel_age = None

        pred_11 = self.sample_next(
            state.frames,
            state.actions,
            action,
            mode,
            (m32, m16, m8, state.z_theme, active_bank, None, rel_odo, rel_age),
            num_steps=num_steps,
            sigma_ctx=sigma_ctx,
            order=order,
        )
        next_frames = torch.cat((state.frames[:, 1:], pred_11.to(state.frames.dtype)[:, None]), dim=1)
        next_actions = torch.cat((state.actions[:, 1:], action[:, None]), dim=1)
        pred_01 = (pred_11 * 0.5 + 0.5).clamp(0.0, 1.0)
        return pred_01, WorldModelState(
            frames=next_frames,
            actions=next_actions,
            mem32=m32,
            mem16=m16,
            mem8=m8,
            z_theme=state.z_theme,
            z_odo=z_odo,
            epi_bank=epi_bank,
            epi_mask=epi_mask,
            epi_odo=epi_odo,
            epi_steps=epi_steps,
            step_idx=next_step,
            snap_count=snap_count,
        )


def load_student_model(weights_path: Path, device: torch.device) -> tuple[WorldModelStudent, dict]:
    """Load the final distilled Student checkpoint strictly on the target device."""
    payload = torch.load(Path(weights_path), map_location=device, weights_only=True)
    model = WorldModelStudent().to(device, memory_format=torch.channels_last)
    model.load_state_dict(payload['weights'], strict=True)
    return model.eval(), payload


class WorldModelSimulator:
    """Interactive simulator supporting 6-frame contexts or single custom images."""

    def __init__(
        self,
        model: WorldModelStudent,
        device: torch.device,
        mode: int,
        num_steps: int = DEFAULT_NUM_STEPS,
        sigma_ctx: float = DEFAULT_SIGMA_CTX,
        order: int = 1,
        amp: bool = True,
    ):
        self.model = model
        self.device = device
        self.mode = torch.tensor([mode], device=device, dtype=torch.long)
        self.action_ids = torch.arange(ACTION_COUNT, device=device, dtype=torch.long)
        self.num_steps = int(num_steps)
        self.sigma_ctx = float(sigma_ctx)
        self.order = int(order)
        self.amp, self.amp_dtype = amp_dtype(device) if amp else (False, torch.float32)
        self.frame = None
        self.state = None

    @torch.inference_mode()
    def reset(self, frames_u8: np.ndarray, actions: np.ndarray) -> np.ndarray:
        ctx = torch.as_tensor(frames_u8, device=self.device)[None].permute(0, 1, 4, 2, 3).float() / 255.0
        acts = torch.as_tensor(actions, device=self.device, dtype=torch.long)[None]
        with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp):
            self.frame, self.state = self.model.start(ctx, acts, self.mode)
        return self.image()

    @torch.inference_mode()
    def reset_from_image(self, image_u8: np.ndarray) -> np.ndarray:
        arr = np.asarray(image_u8, dtype=np.uint8)
        if arr.shape != FRAME_SHAPE:
            raise ValueError(f'Se esperaba imagen RGB {FRAME_SHAPE}, se recibió {arr.shape}.')
        frames6 = np.repeat(arr[None], self.model.CTX_LEN, axis=0)
        actions5 = np.full((self.model.CTX_LEN - 1,), IDLE_ACTION, dtype=np.int64)
        return self.reset(frames6, actions5)

    @torch.inference_mode()
    def advance(self, action: int) -> np.ndarray:
        cmd = self.action_ids[int(action):int(action) + 1]
        with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp):
            self.frame, self.state = self.model.advance(
                self.frame,
                cmd,
                self.mode,
                self.state,
                num_steps=self.num_steps,
                sigma_ctx=self.sigma_ctx,
                order=self.order,
            )
        return self.image()

    def warmup(self, frames_u8: np.ndarray, actions: np.ndarray, count: int = 2) -> None:
        self.reset(frames_u8, actions)
        for _ in range(max(1, count)):
            self.advance(IDLE_ACTION)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def image(self) -> np.ndarray:
        return self.frame[0].permute(1, 2, 0).mul(255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
