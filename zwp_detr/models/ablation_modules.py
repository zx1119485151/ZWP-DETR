import torch
from torch import Tensor, nn
from torch.nn import functional as F

class HaarWavelet2d(nn.Module):

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if x.ndim != 4 or min(x.shape[-2:]) < 1:
            raise ValueError("HaarWavelet2d expects a nonempty BCHW tensor")
        h, w = x.shape[-2:]
        x = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
        a, b = x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2]
        c, d = x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]
        return ((a + b + c + d) * 0.5,
                (a - b + c - d) * 0.5,
                (a + b - c - d) * 0.5,
                (a - b - c + d) * 0.5)

class WaveletDirectionalAttention(nn.Module):

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        if channels < 1 or reduction < 1:
            raise ValueError("channels and reduction must be positive")
        self.channels = channels
        self.haar = HaarWavelet2d()
        mid = max(8, channels // reduction)
        self.reduce = nn.Sequential(nn.Conv2d(4 * channels, mid, 1), nn.SiLU())
        self.gate_h = nn.Conv2d(mid, channels, 1)
        self.gate_w = nn.Conv2d(mid, channels, 1)
        for head in (self.gate_h, self.gate_w):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError("WaveletDirectionalAttention expects BCHW with configured channels")
        amplitudes = torch.cat([band.abs() for band in self.haar(x)], dim=1)
        h, w = amplitudes.shape[-2:]
        along_h = amplitudes.mean(dim=3, keepdim=True)
        along_w = amplitudes.mean(dim=2, keepdim=True).transpose(2, 3)
        descriptor = self.reduce(torch.cat((along_h, along_w), dim=2))
        gate_h, gate_w = torch.split(descriptor, (h, w), dim=2)
        gate_h = 2.0 * self.gate_h(gate_h).sigmoid()
        gate_w = 2.0 * self.gate_w(gate_w.transpose(2, 3)).sigmoid()
        gate_h = F.interpolate(gate_h, size=(x.shape[2], 1), mode="nearest")
        gate_w = F.interpolate(gate_w, size=(1, x.shape[3]), mode="nearest")
        return x * gate_h * gate_w

class PixelShuffleUpsample(nn.Module):

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError("channels must be positive")
        self.channels = channels
        self.expand = nn.Conv2d(channels, 4 * channels, 1, bias=False)
        self.shuffle = nn.PixelShuffle(2)
        with torch.no_grad():
            self.expand.weight.zero_()
            indices = torch.arange(channels)
            for phase in range(4):
                self.expand.weight[4 * indices + phase, indices, 0, 0] = 1.0

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError("PixelShuffleUpsample expects BCHW with configured channels")
        return self.shuffle(self.expand(x))

class P2DetailFusion(nn.Module):

    def __init__(self, in_channels: int = 64, mid_channels: int = 64,
                 out_channels: int = 256) -> None:
        super().__init__()
        if min(in_channels, mid_channels, out_channels) < 1:
            raise ValueError("P2 detail channels must be positive")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.branch = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels), nn.SiLU(),
            nn.Conv2d(mid_channels, mid_channels, 3, stride=2, padding=1,
                      groups=mid_channels, bias=False),
            nn.BatchNorm2d(mid_channels), nn.SiLU(),
            nn.Conv2d(mid_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, p2: Tensor, p3: Tensor) -> Tensor:
        if p2.ndim != 4 or p3.ndim != 4:
            raise ValueError("P2 fusion expects two BCHW tensors")
        if p2.shape[0] != p3.shape[0] or p2.shape[1] != self.in_channels or p3.shape[1] != self.out_channels:
            raise ValueError("P2 fusion received incorrect batch/channels")
        detail = self.branch(p2)
        if detail.shape != p3.shape:
            raise ValueError("P2 spatial size must downsample by stride 2 to match P3")
        return p3 + self.alpha * detail

class EfficientChannelAttention(nn.Module):

    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        if channels < 1 or kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("ECA requires positive channels and odd positive kernel_size")
        self.channels = channels
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.channels or min(x.shape[-2:]) < 1:
            raise ValueError("ECA expects nonempty BCHW with configured channels")
        descriptor = x.mean(dim=(2, 3)).unsqueeze(1)
        gate = self.conv(descriptor).sigmoid().squeeze(1).unsqueeze(-1).unsqueeze(-1)
        return x * gate

class ChannelSpatialAttention(nn.Module):

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        if channels < 1 or reduction < 1:
            raise ValueError("CBAM channels and reduction must be positive")
        self.channels = channels
        mid = max(1, channels // reduction)
        self.channel_mlp = nn.Sequential(nn.Conv2d(channels, mid, 1, bias=False),
                                         nn.ReLU(), nn.Conv2d(mid, channels, 1, bias=False))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.channels or min(x.shape[-2:]) < 1:
            raise ValueError("CBAM expects nonempty BCHW with configured channels")
        channel = (self.channel_mlp(x.mean(dim=(2, 3), keepdim=True)) +
                   self.channel_mlp(x.amax(dim=(2, 3), keepdim=True))).sigmoid()
        attended = x * channel
        spatial = self.spatial(torch.cat((attended.mean(dim=1, keepdim=True),
                                          attended.amax(dim=1, keepdim=True)), dim=1)).sigmoid()
        return attended * spatial

class CARAFEUpsample(nn.Module):

    def __init__(self, channels: int, scale_factor: int = 2, up_kernel: int = 5,
                 up_group: int = 1, encoder_kernel: int = 3,
                 encoder_dilation: int = 1, compressed_channels: int = 64) -> None:
        super().__init__()
        if channels < 1 or up_group < 1 or channels % up_group:
            raise ValueError("CARAFE channels must be positive and divisible by up_group")
        if scale_factor < 1 or compressed_channels < 1 or encoder_dilation < 1:
            raise ValueError("CARAFE scale, compressed channels and dilation must be positive")
        if up_kernel < 1 or encoder_kernel < 1 or up_kernel % 2 == 0 or encoder_kernel % 2 == 0:
            raise ValueError("CARAFE kernels must be odd positive integers")
        self.channels = channels
        self.scale_factor = scale_factor
        self.up_kernel = up_kernel
        self.up_group = up_group
        self.encoder_kernel = encoder_kernel
        self.encoder_dilation = encoder_dilation
        self.compressed_channels = compressed_channels
        self.channel_compressor = nn.Conv2d(channels, compressed_channels, 1)
        self.content_encoder = nn.Conv2d(
            compressed_channels,
            up_kernel * up_kernel * up_group * scale_factor * scale_factor,
            encoder_kernel,
            padding=int((encoder_kernel - 1) * encoder_dilation / 2),
            dilation=encoder_dilation,
        )
        self._init_weights()

    def _init_weights(self) -> None:

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
        nn.init.normal_(self.content_encoder.weight, std=0.001)
        nn.init.zeros_(self.content_encoder.bias)
        nn.init.zeros_(self.channel_compressor.bias)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.channels or min(x.shape[-2:]) < 1:
            raise ValueError("CARAFE expects nonempty BCHW with configured channels")
        b, c, h, w = x.shape
        s = self.scale_factor
        g = self.up_group
        kk = self.up_kernel * self.up_kernel

        mask = self.content_encoder(self.channel_compressor(x))
        mask = mask.view(b, g, kk, s * s, h, w).softmax(dim=2).view(b, g, kk, s, s, h, w)

        group_stride = c // g
        groups = x.view(b, g, group_stride, h, w)
        pad = self.up_kernel // 2
        padded = F.pad(groups, (pad, pad, pad, pad))
        out = groups.new_zeros((b, g, group_stride, s, s, h, w))

        for ky in range(self.up_kernel):
            for kx in range(self.up_kernel):
                patch = padded[..., ky:ky + h, kx:kx + w]
                weight = mask[:, :, ky * self.up_kernel + kx].unsqueeze(2)
                out.addcmul_(weight, patch.unsqueeze(3).unsqueeze(4))
        return out.permute(0, 1, 2, 5, 3, 6, 4).reshape(b, c, h * s, w * s)

class DySample(nn.Module):

    def __init__(self, in_channels: int, scale_factor: int = 2, style: str = "lp",
                 groups: int = 4, dyscope: bool = False) -> None:
        super().__init__()
        if style not in ("lp", "pl"):
            raise ValueError("DySample style must be lp or pl")
        if scale_factor < 1 or groups < 1 or in_channels < 1:
            raise ValueError("DySample scale, groups and channels must be positive")
        if in_channels < groups or in_channels % groups:
            raise ValueError("DySample in_channels must be divisible by groups")
        if style == "pl" and (in_channels < scale_factor ** 2 or in_channels % scale_factor ** 2):
            raise ValueError("DySample style=pl requires in_channels divisible by scale_factor**2")
        self.channels = in_channels
        self.scale_factor = scale_factor
        self.style = style
        self.groups = groups
        if style == "pl":
            in_channels = in_channels // scale_factor ** 2
            out_channels = 2 * groups
        else:
            out_channels = 2 * groups * scale_factor ** 2
        self.offset = nn.Conv2d(in_channels, out_channels, 1)
        nn.init.normal_(self.offset.weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.offset.bias)
        if dyscope:
            self.scope = nn.Conv2d(in_channels, out_channels, 1, bias=False)
            nn.init.zeros_(self.scope.weight)
        self.register_buffer("init_pos", self._init_pos())

    def _init_pos(self) -> Tensor:
        h = torch.arange((-self.scale_factor + 1) / 2,
                         (self.scale_factor - 1) / 2 + 1) / self.scale_factor
        return torch.stack(torch.meshgrid([h, h], indexing="ij")).transpose(1, 2).repeat(
            1, self.groups, 1).reshape(1, -1, 1, 1)

    def sample(self, x: Tensor, offset: Tensor) -> Tensor:
        b, _, h, w = offset.shape
        offset = offset.view(b, 2, -1, h, w)
        coords_h = torch.arange(h) + 0.5
        coords_w = torch.arange(w) + 0.5
        coords = torch.stack(torch.meshgrid([coords_w, coords_h], indexing="ij")).transpose(
            1, 2).unsqueeze(1).unsqueeze(0).type(x.dtype).to(x.device)
        normalizer = torch.tensor([w, h], dtype=x.dtype, device=x.device).view(1, 2, 1, 1, 1)
        coords = 2 * (coords + offset) / normalizer - 1
        coords = F.pixel_shuffle(coords.view(b, -1, h, w), self.scale_factor).view(
            b, 2, -1, self.scale_factor * h, self.scale_factor * w)
        coords = coords.permute(0, 2, 3, 4, 1).contiguous().flatten(0, 1)
        return F.grid_sample(x.reshape(b * self.groups, -1, h, w), coords,
                             mode="bilinear", align_corners=False,
                             padding_mode="border").view(
                                 b, -1, self.scale_factor * h, self.scale_factor * w)

    def forward_lp(self, x: Tensor) -> Tensor:
        if hasattr(self, "scope"):
            offset = self.offset(x) * self.scope(x).sigmoid() * 0.5 + self.init_pos
        else:
            offset = self.offset(x) * 0.25 + self.init_pos
        return self.sample(x, offset)

    def forward_pl(self, x: Tensor) -> Tensor:
        x_ = F.pixel_shuffle(x, self.scale_factor)
        if hasattr(self, "scope"):
            offset = F.pixel_unshuffle(
                self.offset(x_) * self.scope(x_).sigmoid(), self.scale_factor) * 0.5 + self.init_pos
        else:
            offset = F.pixel_unshuffle(self.offset(x_), self.scale_factor) * 0.25 + self.init_pos
        return self.sample(x, offset)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.channels or min(x.shape[-2:]) < 1:
            raise ValueError("DySample expects nonempty BCHW with configured channels")
        if self.style == "pl":
            return self.forward_pl(x)
        return self.forward_lp(x)
