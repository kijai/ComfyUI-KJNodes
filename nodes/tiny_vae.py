"""Loaders for tiny VAE decoders that ComfyUI core can't build yet.

TinyVAEDecoder handles flat TAESD-style decoders. Core's Decoder hardcodes a 64-wide stack
with 3 upsamples, so anything else fails to load — the 2D taeh3 is 96 wide with 4. The
architecture is recoverable from the checkpoint: keys are positional module indices, so
`N.conv.0.weight` is a Block, `N.weight` a conv, and the gaps are parameterless modules.

TAEHVDecoder handles the temporal taehv format, which core builds but can't size for H3.
"""

import logging

import torch
import torch.nn as nn

import comfy.model_management
import comfy.utils
from comfy.taesd.taesd import Block, Clamp, conv


def build_tae_decoder(sd):
    by_index = {}
    for k, v in sd.items():
        head, _, rest = k.partition(".")
        if not head.isdigit():
            raise ValueError(f"not a flat TAE decoder state dict (unexpected key '{k}')")
        by_index.setdefault(int(head), {})[rest] = v

    modules = []
    for i in range(max(by_index) + 1):
        entry = by_index.get(i)
        if entry is None:
            # index 0 is the input Clamp, 2 the ReLU after the input conv, the rest are upsamples
            modules.append(Clamp() if i == 0 else nn.ReLU() if i == 2 else nn.Upsample(scale_factor=2))
        elif "conv.0.weight" in entry:
            w = entry["conv.0.weight"]
            # only pass the kwarg when it's needed — older ComfyUI has no midblock-GN variant
            if "pool.0.weight" in entry:
                modules.append(Block(w.shape[1], w.shape[0], use_midblock_gn=True))
            else:
                modules.append(Block(w.shape[1], w.shape[0]))
        elif "weight" in entry:
            w = entry["weight"]
            modules.append(conv(w.shape[1], w.shape[0], bias="bias" in entry))
        else:
            raise ValueError(f"unrecognized TAE decoder module at index {i}: {sorted(entry)}")
    return nn.Sequential(*modules)


class TinyVAEDecoder:
    """Decode-only tiny VAE. decode() is float32 in [0, 1] like the TAE family; decode_video() is uint8.

    Multi-exit checkpoints add "exit.N.*" RGB heads on the trunk output at index N. With max_res set,
    decoding stops at the first exit whose long side reaches it, so the cost follows the preview size
    instead of the latent size."""

    def __init__(self, sd, device=None, dtype=None, max_res=0):
        exit_sd = {k[len("exit."):]: sd.pop(k) for k in list(sd) if k.startswith("exit.")}
        # keys may carry a "taesd_decoder."/"decoder." prefix; strip whatever is common
        prefix = ""
        first = next(iter(sd))
        if not first.split(".")[0].isdigit():
            prefix = first.split(".")[0] + "."
            sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}

        self.device = device if device is not None else comfy.model_management.vae_device()
        self.dtype = dtype if dtype is not None else comfy.model_management.vae_dtype(
            self.device, [torch.float16, torch.bfloat16])
        self.model = build_tae_decoder(sd)
        self.model.load_state_dict(sd)
        self.model = _place(self.model, self.device, self.dtype)

        self.latent_channels = self.model[1].weight.shape[1]
        self.upscale_ratio = 2 ** sum(isinstance(m, nn.Upsample) for m in self.model)

        self.max_res = max_res
        self.exits = []  # (scale, trunk prefix, head), shallowest first
        if exit_sd:
            heads = nn.ModuleDict({i: conv(exit_sd[f"{i}.weight"].shape[1], exit_sd[f"{i}.weight"].shape[0])
                                   for i in {k.split(".")[0] for k in exit_sd}})
            heads.load_state_dict(exit_sd)
            heads = _place(heads, self.device, self.dtype)
            for i in sorted(heads, key=int):
                trunk = self.model[:int(i) + 1]
                self.exits.append((2 ** sum(isinstance(m, nn.Upsample) for m in trunk), trunk, heads[i]))

    def _run(self, x):
        if self.max_res > 0:
            side = max(x.shape[-2:])
            for scale, trunk, head in self.exits:
                if side * scale >= self.max_res:
                    return head(trunk(x))
        return self.model(x)

    def decode(self, latent):
        """[B, C, H, W] -> [B, 3, H*ratio, W*ratio], float32 on the input device (ratio is the exit's)."""
        out = self._run(latent.to(device=self.device, dtype=self.dtype))
        return out.to(device=latent.device, dtype=torch.float32)

    def decode_video(self, latent, frame_indices=None):
        """[B, C, T, H, W] -> [T, 3, H*ratio, W*ratio] uint8 on the CPU. Decodes one frame at a time
        in the model dtype and casts before the host copy, so the GPU never holds more than one frame;
        frames land directly in the preallocated output instead of a second stack copy."""
        x = latent[0]
        indices = list(range(x.shape[1])) if frame_indices is None else list(frame_indices)
        out = None
        for i, t in enumerate(indices):
            f = self._run(x[:, t].unsqueeze(0).to(device=self.device, dtype=self.dtype))[0]
            f = f.clamp_(0, 1).mul_(255).to(torch.uint8)
            if out is None:
                out = torch.empty((len(indices),) + tuple(f.shape), dtype=torch.uint8)
            out[i].copy_(f)
        return out


def _place(model, device, dtype):
    model = model.eval().to(device=device, dtype=dtype)
    if torch.device(device).type == "cuda":
        model.to(memory_format=torch.channels_last)
    return model


def is_taehv_state_dict(sd):
    return "decoder.1.weight" in sd and "decoder.22.bias" in sd


class TAEHVDecoder:
    """Temporal tiny VAE (madebyollin/taehv), decode only."""

    def __init__(self, sd, device=None, dtype=None):
        from comfy.taesd.taehv import TAEHV, conv

        latent_channels = sd["decoder.1.weight"].shape[1]
        # final conv emits image_channels * patch_size**2
        patch_size = max(1, int(round((sd["decoder.22.bias"].shape[0] / 3) ** 0.5)))
        model = TAEHV(latent_channels=latent_channels)
        # core derives patch_size from the channel count and has no entry for H3's 24;
        # those two convs are the only parts of the model that depend on it
        if model.patch_size != patch_size:
            model.patch_size = patch_size
            model.encoder[0] = conv(3 * patch_size ** 2, model.encoder[0].out_channels)
            model.decoder[-1] = conv(model.decoder[-1].in_channels, 3 * patch_size ** 2)
        model.load_state_dict(sd)
        del model.encoder  # decode only, so keep it off the device entirely

        self.device = device if device is not None else comfy.model_management.vae_device()
        self.dtype = dtype if dtype is not None else comfy.model_management.vae_dtype(
            self.device, [torch.float16, torch.bfloat16])
        self.model = _place(model, self.device, self.dtype)
        self.latent_channels = latent_channels
        self.upscale_ratio = patch_size * 2 ** sum(isinstance(m, nn.Upsample) for m in model.decoder)
        self.is_h3 = latent_channels == 24 and patch_size == 2

    def _decode(self, latent):
        # [B, C, T, H, W] -> [B, 3, T*t_upscale - trim, H*ratio, W*ratio] on the intermediate device
        # (CPU unless --gpu-only); frames stream off the GPU one at a time inside the memblock loop
        return self.model.decode(latent.to(device=self.device, dtype=self.dtype))

    def decode(self, latent):
        """[B, C, H, W] -> [B, 3, H*ratio, W*ratio], decoded as a single frame."""
        return self._decode(latent.unsqueeze(2))[:, :, 0]

    def _decode_h3_full(self, latent):
        """Whole-clip decode in H3's own chunking, so the frame count comes out exact."""
        # H3's VAE codes 17 pixel frames per 5 latent tokens: trim each chunk's prefix
        # rather than once globally, then drop the encoder's 3-token tail pad
        from comfy.taesd.taehv import apply_model_with_memblocks

        m = self.model
        x = m.process_in(latent.to(device=self.device, dtype=self.dtype)).movedim(2, 1)
        x = apply_model_with_memblocks(m.decoder, x, m.parallel, False,
                                       output_device=comfy.model_management.intermediate_device(),
                                       patch_size=m.patch_size, decode=True)
        chunk = 5 * m.t_upscale
        x = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, 0, 0, -x.shape[1] % chunk))
        x = x.unflatten(1, (-1, chunk))[:, :, m.frames_to_trim:].flatten(1, 2)
        x = x[:, :-3 * m.t_upscale]
        return x.movedim(2, 1)

    def _decode_tokens(self, latent, tokens):
        """[B, C, T, H, W] -> [n, 3, H*ratio, W*ratio]: the last pixel frame of each latent token in
        `tokens`, with the same values the whole-clip decode gives them."""
        # a MemBlock only reads the previous frame of its own input, so a frame depends on a short
        # window of tokens: walk back from the picks and skip all the work outside their cone
        from collections import deque
        from comfy.taesd.taehv import MemBlock, TGrow

        m, dec = self.model, self.model.decoder
        picks = [t * m.t_upscale + m.frames_to_trim for t in tokens]
        need, cur = [None] * len(dec), set(picks)  # need[i]: frames block i has to emit
        for i in range(len(dec) - 1, -1, -1):
            need[i] = cur
            if isinstance(dec[i], TGrow):
                cur = {j // dec[i].stride for j in cur}
            elif isinstance(dec[i], MemBlock):
                cur = cur | {j - 1 for j in cur if j > 0}

        x = m.process_in(latent[:1])
        out_device = comfy.model_management.intermediate_device()
        frames, mem = {}, [None] * len(dec)
        for t in sorted(cur):
            queue = deque([(x[:, :, t].to(device=self.device, dtype=self.dtype), 0, t)])
            while queue:
                xt, i, j = queue.popleft()
                if i == len(dec):
                    if m.patch_size > 1:
                        xt = torch.nn.functional.pixel_shuffle(xt, m.patch_size)
                    frames[j] = xt[0].to(out_device)
                    continue
                b = dec[i]
                if isinstance(b, MemBlock):
                    # a frame wanted only as the next one's memory is stored without running the block
                    if j in need[i]:
                        queue.appendleft((b(xt, mem[i] if j > 0 else torch.zeros_like(xt)), i + 1, j))
                    mem[i] = xt
                elif isinstance(b, TGrow):
                    xt = b(xt)
                    for k in reversed(range(b.stride)):
                        if j * b.stride + k in need[i]:
                            queue.appendleft((xt[k:k + 1], i + 1, j * b.stride + k))
                else:
                    queue.appendleft((b(xt), i + 1, j))
        return torch.stack([frames[p] for p in picks])

    def decode_video(self, latent, frame_indices=None):
        """[B, C, T, H, W] -> [n, 3, H*ratio, W*ratio] on the intermediate device, no repack."""
        if frame_indices is None or len(frame_indices) >= latent.shape[2]:
            # whole clip asked for, so decode it properly — this returns every pixel frame,
            # which is more than the latent frame count (17 per 5 tokens for H3)
            if self.is_h3:
                out = self._decode_h3_full(latent[:1])
                if out.shape[2] > 0:
                    return out[0].movedim(0, 1)
            return self._decode(latent[:1])[0].movedim(0, 1)
        return self._decode_tokens(latent, frame_indices)


def load_tiny_vae_decoder(name, device=None, dtype=None, max_res=0):
    """Load by vae_approx filename. Returns None (and logs) if it can't be used.
    max_res picks the exit of multi-exit 2D decoders; the other decoders always decode in full."""
    import folder_paths

    path = folder_paths.get_full_path("vae_approx", name)
    if path is None:
        logging.warning(f"[KJ TinyVAE] '{name}' not found in models/vae_approx.")
        return None
    try:
        sd = comfy.utils.load_torch_file(path, safe_load=True)
        if is_taehv_state_dict(sd):
            return TAEHVDecoder(sd, device=device, dtype=dtype)
        return TinyVAEDecoder(sd, device=device, dtype=dtype, max_res=max_res)
    except Exception as e:
        logging.warning(f"[KJ TinyVAE] Could not load '{name}': {e}")
        return None
