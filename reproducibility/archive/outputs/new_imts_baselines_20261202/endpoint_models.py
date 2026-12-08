"""Adapters for the pinned authors' models and the single-endpoint TBR task."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream"
MODEL_INFO = {
    "vimts": ("WHU-HZY/VIMTS", "579e0ce260cb073b55178738e449b3b4b2642d2f"),
    "tfmixer": ("decisionintelligence/TFMixer", "af3c44e33e05519f93fb244c513eecb0afb9382b"),
    "llapdiff": ("pixelhero98/LLapDiffusion", "0631e65cbac59d23822205573ebc7e180ecf0487"),
}
WIDTH = 32
PATCHES = 6


def context_head(size, out=1):
    return nn.Sequential(nn.Linear(size, WIDTH), nn.GELU(), nn.Linear(WIDTH, out))


class TFMixerEndpoint(nn.Module):
    def __init__(self, size, channels, _):
        super().__init__()
        path = UPSTREAM / "tfmixer/models/TFMixer.py"
        spec = importlib.util.spec_from_file_location("author_tfmixer", path)
        source = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(source)
        self.core = source.Model(SimpleNamespace(
            task_name="short_term_forecast", d_model=WIDTH, enc_in=channels,
            dropout=0.0, tfmixer_num_freqs=16, tfmixer_npatch=8,
            tfmixer_te_dim=16, tfmixer_nlayer=1, tfmixer_tf_layer=2,
            tfmixer_K=8, mask_revin=False, features="M"))
        self.static = context_head(size)

    def forecast(self, x):
        result = self.core(x["values"], x["times"], x["mask"], y_mark=x["query"])
        point = result["pred"][:, 0, -1] + self.static(x["context"])[:, 0]
        return point, result["recon_loss"]

    def loss(self, x, y):
        point, auxiliary = self.forecast(x)
        return F.l1_loss(point, y) + 0.5 * auxiliary

    def predict(self, x, _):
        return self.forecast(x)[0]


def time_patches(x):
    values, mask, times = (x[k] for k in ("values", "mask", "times"))
    active = mask.bool().any(-1)
    fraction = times[:, :, 0] / x["query"][:, :, 0].clamp_min(1e-6)
    bins = (fraction * PATCHES).long().clamp(0, PATCHES - 1)
    assigned = bins[:, None, :].eq(torch.arange(PATCHES, device=values.device)[None, :, None])
    active = assigned & active[:, None, :]
    length = max(int(active.sum(2).max()), 1)
    # Each patch retains every active observation, in source order.
    positions = torch.arange(values.shape[1], device=values.device)
    order = torch.where(active, positions, positions + values.shape[1]).argsort(2)[:, :, :length]
    rows = torch.arange(len(values), device=values.device)[:, None, None]
    keep = active.gather(2, order)[..., None]
    return values[rows, order] * keep, times[rows, order].expand_as(values[rows, order]), mask[rows, order] * keep


class VIMTSEndpoint(nn.Module):
    def __init__(self, size, channels, _):
        super().__init__()
        sys.path.insert(0, str(ROOT / "runtime/vimts/IMTS"))
        from lib.models.visionts.model import VisionTS

        torch.autograd.set_detect_anomaly(False)
        args = SimpleNamespace(
            ndim=channels, npatch=PATCHES, te_dim=5, hid_dim=WIDTH,
            history=48, pred_window=8, stride=8, patch_size=8, hop=2,
            node_dim=5, nlayer=3, wo_gcn=False, train_mode="fine-tune",
            mask_flag=False, periodicity=None, mask_ratio=0.6, apply_lora=False,
            lora_r=0, lora_alpha=1, lora_dropout=0.0, merge_weights=False,
            encoder_only=False)
        self.core = VisionTS(args, arch="mae_base", finetune_type="full", load_ckpt=False)
        asset = ROOT / "assets/mae_visualize_vit_base.pth"
        weights = torch.load(asset, map_location="cpu", weights_only=True)["model"]
        visual = self.core.vision_model
        expected = visual.state_dict()
        compatible = {k: v for k, v in weights.items()
                      if k in expected and expected[k].shape == v.shape
                      and k not in ("pos_embed", "decoder_pos_embed")}
        if not ("blocks.0.attn.qkv.weight" in compatible and
                "blocks.11.attn.qkv.weight" in compatible and
                "decoder_blocks.7.attn.qkv.weight" in compatible):
            raise ValueError("The visual checkpoint does not contain the expected MAE backbone")
        visual.load_state_dict(compatible, strict=False)
        # Train all newly introduced IMTS layers and the pretrained LayerNorms.
        for name, param in visual.named_parameters():
            if name in compatible:
                param.requires_grad_("norm" in name)
        self.static = context_head(size)

    def mode(self, name):
        self.core.train_mode = name
        self.core.vision_model.train_mode = name

    def pretrain_loss(self, x, _):
        self.mode("pre-train")
        value, time, mask = time_patches(x)
        reconstructed, repeated_mask = self.core(x=value, tt=time, tt_mask=mask)
        b, m, length, n = value.shape
        target = value.permute(0, 3, 1, 2).reshape(b, -1)
        removed = repeated_mask[:, :m].reshape(b, n, m, 1).expand(b, n, m, length).reshape(b, -1)
        known = mask.permute(0, 3, 1, 2).reshape(b, -1) * removed
        err = (reconstructed.reshape(b, -1).float() - target).square()
        return (err * known).sum() / known.sum().clamp_min(1)

    def predict(self, x, _):
        self.mode("fine-tune")
        value, time, mask = time_patches(x)
        # Upstream squeezes singleton batch and query axes. Repeat an identical
        # timestamp (and singleton patient) and retain the first prediction.
        singleton = len(value) == 1
        if singleton:
            value, time, mask = (t.repeat(2, 1, 1, 1) for t in (value, time, mask))
        query = x["query"][:, :, 0].repeat(1, 2)
        if singleton:
            query = query.repeat(2, 1)
        patch = torch.zeros_like(query, dtype=torch.long)
        forecast = self.core(tp_to_predict=query, x=value, tt=time, tt_mask=mask, pred_patch_index=patch)
        return forecast[:len(x["context"]), 0, -1] + self.static(x["context"])[:, 0]

    def loss(self, x, y):
        return F.l1_loss(self.predict(x, None).float(), y)


class LLapDiffEndpoint(nn.Module):
    def __init__(self, size, channels, length):
        super().__init__()
        sys.path.insert(0, str(ROOT / "runtime/llapdiff"))
        from llapdiffusion.latent_space.latent_vae import LatentVAE
        from llapdiffusion.models.llapdiff import LLapDiff
        from llapdiffusion.models.llapdiff_utils import diffusion_loss, sample_t_uniform
        from llapdiffusion.models.summarizer import LaplaceAE

        self.loss_fn = diffusion_loss
        self.sample_t = sample_t_uniform
        self.latent = 8
        self.vae = LatentVAE(1, WIDTH, self.latent, enc_layers=1, enc_heads=4,
                             enc_ff=64, dec_layers=1, dec_heads=4, dec_ff=64,
                             dropout=0.0)
        self.summary = LaplaceAE(1, channels, length, mix_dim=WIDTH, out_len=8,
                                 context_dim=WIDTH, enc_layers=2, n_heads=4,
                                 irreg_pooling="residual", pos_encoding="continuous_rope")
        self.static = context_head(size, WIDTH)
        self.core = LLapDiff(self.latent, WIDTH, num_layers=2, num_heads=4,
                             laplace_k=8, timesteps=1000, predict_type="v")
        self.register_buffer("latent_mean", torch.zeros(1, 1, self.latent))
        self.register_buffer("latent_std", torch.ones(1, 1, self.latent))

    @staticmethod
    def tokens(y):
        return torch.stack((y, torch.ones_like(y)), -1)[:, None, None, :]

    def summarize(self, x):
        history = x["values"][:, :, None, :]
        difference = torch.diff(history, dim=1, prepend=history[:, :1])
        valid = torch.ones((len(history), 1), device=history.device, dtype=torch.bool)
        summary, aux = self.summary(history, pad_mask=valid, dt=x["times"],
                                    ctx_diff=difference, obs_mask=x["mask"][:, :, None, :])
        return summary, aux, valid

    def pretrain_loss(self, x, y):
        regenerated, mu, logvar = self.vae(self.tokens(y))
        kl = (mu.square() + logvar.exp() - 1 - logvar).mean() / 2
        _, aux, entity = self.summarize(x)
        return F.mse_loss(regenerated[:, 0, 0, 0], y) + .001 * kl + self.summary.recon_loss(aux, entity)

    @torch.no_grad()
    def finish_pretraining(self, y):
        self.vae.eval().requires_grad_(False)
        self.summary.eval().requires_grad_(False)
        latent, _ = self.vae.encode_mu(self.tokens(y))
        self.latent_mean.copy_(latent.mean(0, keepdim=True))
        self.latent_std.copy_(latent.std(0, keepdim=True).clamp_min(.01))

    def conditioning(self, x):
        self.summary.eval()
        with torch.no_grad():
            tokens, _, _ = self.summarize(x)
        return torch.cat((tokens, self.static(x["context"])[:, None, :]), dim=1)

    def loss(self, x, y):
        with torch.no_grad():
            latent, _ = self.vae.encode_mu(self.tokens(y))
            latent = (latent - self.latent_mean) / self.latent_std
        t = self.sample_t(self.core.scheduler, len(y), y.device)
        return self.loss_fn(self.core, self.core.scheduler, latent, t,
                            cond_summary=self.conditioning(x), dt=x["query"][:, :, 0])

    def predict(self, x, generator):
        samples = 8
        condition = self.conditioning(x).repeat_interleave(samples, dim=0)
        time = x["query"][:, :, 0].repeat_interleave(samples, dim=0)
        latent = self.core.generate((len(condition), 1, self.latent), steps=12,
                                    guidance_strength=1.0, cfg_rescale=False,
                                    cond_summary=condition, dt=time, generator=generator)
        latent = latent * self.latent_std + self.latent_mean
        entity = torch.zeros((len(latent), 1), device=latent.device, dtype=torch.bool)
        return self.vae.decode_mu(latent, entity).reshape(-1, samples).mean(1)


MODELS = {"tfmixer": TFMixerEndpoint, "vimts": VIMTSEndpoint, "llapdiff": LLapDiffEndpoint}
