"""Experiment A: Motion-as-Presence Role Decoupled Detection Model.

Scientific Objective:
Test whether motion's primary contribution stems from presence/classification
or bounding box geometry:
    F_RGB = Backbone(I_t)
    F_M = MotionEncoder(M_t)
    F_fused = Fuse(F_RGB, F_M)

Variants supported:
- 'rgb':        cls = F_RGB,   reg = F_RGB
- 'g0':         cls = F_fused, reg = F_fused
- 'motion_cls': cls = F_fused, reg = F_RGB (Regression NEVER touches motion in computation graph)
- 'motion_reg': cls = F_RGB,   reg = F_fused (Classification NEVER touches motion in computation graph)
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import Tensor, nn
from ultralytics.nn.modules.head import Detect
from ultralytics.nn.tasks import DetectionModel


class ConvBNAct(nn.Sequential):
    """Bias-free convolution, batch normalization, and SiLU activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        *,
        groups: int = 1,
    ) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels, eps=0.001, momentum=0.03),
            nn.SiLU(inplace=True),
        )


class MotionEncoderPyramid(nn.Module):
    """Encode one residual at P2/P3/P4 or P3/P4/P5."""

    def __init__(self, in_channels: int = 1, motion_width: int = 8, *, first_stride: int = 4) -> None:
        super().__init__()
        if first_stride not in (4, 8):
            raise ValueError(f"Unsupported motion pyramid start stride: {first_stride}")
        stem_width = max(motion_width // 2, 1)
        # Input: 640x640x1
        # P1/2: stride 2 -> 320x320
        self.p1 = nn.Sequential(
            ConvBNAct(in_channels, stem_width, kernel_size=3, stride=2),
            ConvBNAct(stem_width, motion_width, kernel_size=3),
        )
        # P2: stride 4 -> 160x160
        self.p2 = ConvBNAct(motion_width, motion_width, kernel_size=3, stride=2)
        # P3: stride 8 -> 80x80
        self.p3 = ConvBNAct(motion_width, motion_width, kernel_size=3, stride=2)
        # P4: stride 16 -> 40x40
        self.p4 = ConvBNAct(motion_width, motion_width, kernel_size=3, stride=2)
        self.p5 = ConvBNAct(motion_width, motion_width, kernel_size=3, stride=2) if first_stride == 8 else None

    def forward(self, m: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x1 = self.p1(m)
        x2 = self.p2(x1)
        x3 = self.p3(x2)
        x4 = self.p4(x3)
        p5 = getattr(self, "p5", None)  # Older P234 checkpoints have no P5 attribute.
        if p5 is not None:
            return x3, x4, p5(x4)
        return x2, x3, x4


class MultiScaleMotionFusion(nn.Module):
    """G0-style interaction at each Detect scale with identity initialization."""

    def __init__(
        self, rgb_channels: tuple[int, int, int] = (24, 64, 128), motion_width: int = 8, *, first_stride: int = 4,
    ) -> None:
        super().__init__()
        self.encoder = MotionEncoderPyramid(in_channels=1, motion_width=motion_width, first_stride=first_stride)
        self.interactions = nn.ModuleList([
            nn.Sequential(
                ConvBNAct(c_rgb + motion_width, c_rgb, kernel_size=1),
                ConvBNAct(c_rgb, c_rgb, kernel_size=3, groups=c_rgb),
                nn.Conv2d(c_rgb, c_rgb, kernel_size=1, bias=False),
            )
            for c_rgb in rgb_channels
        ])
        self.residual_scales = nn.ParameterList([
            nn.Parameter(torch.tensor(0.0)) for _ in rgb_channels
        ])

    def forward(self, f_rgb: list[Tensor], m_raw: Tensor) -> list[Tensor]:
        m_feats = self.encoder(m_raw)
        active = (m_raw.amax(dim=(1, 2, 3), keepdim=True) > 0).to(dtype=f_rgb[0].dtype)

        f_fused = []
        for f_r, m_f, interact, scale in zip(f_rgb, m_feats, self.interactions, self.residual_scales, strict=True):
            delta = interact(torch.cat((f_r, m_f), dim=1))
            f_fused.append(f_r + active * scale * delta)
        return f_fused


class RoleDecoupledDetect(Detect):
    """YOLOv8 Detect head supporting separate feature routing for regression and classification."""

    def __init__(self, orig_detect: Detect, mode: str = "motion_cls") -> None:
        super(Detect, self).__init__()
        for k, v in orig_detect.__dict__.items():
            self.__dict__[k] = v
        self._modules = orig_detect._modules
        self._parameters = orig_detect._parameters
        self._buffers = orig_detect._buffers
        if mode not in {"rgb", "late_both", "both", "g0", "motion_cls", "motion_reg"}:
            raise ValueError(f"Invalid mode: {mode}")
        self.mode = "late_both" if mode in {"g0", "both"} else mode

    def forward_head(
        self,
        x: Any,
        box_head: nn.Module = None,
        cls_head: nn.Module = None,
    ) -> dict[str, Tensor]:
        if box_head is None or cls_head is None:
            return dict()

        if isinstance(x, tuple) and len(x) == 2:
            feat_rgb, feat_fused = x
        else:
            feat_rgb = x
            feat_fused = x

        if self.mode == "motion_cls":
            f_reg = feat_rgb
            f_cls = feat_fused
        elif self.mode == "motion_reg":
            f_reg = feat_fused
            f_cls = feat_rgb
        elif self.mode == "rgb":
            f_reg = feat_rgb
            f_cls = feat_rgb
        elif self.mode in {"late_both", "both", "g0"}:
            f_reg = feat_fused
            f_cls = feat_fused
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        bs = f_reg[0].shape[0]
        boxes = torch.cat([box_head[i](f_reg[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1)
        scores = torch.cat([cls_head[i](f_cls[i]).view(bs, self.nc, -1) for i in range(self.nl)], dim=-1)
        return dict(boxes=boxes, scores=scores, feats=f_reg)

    def forward(self, x: Any):
        preds = self.forward_head(x, **self.one2many)
        if self.end2end:
            if isinstance(x, tuple):
                x_detach = ([xi.detach() for xi in x[0]], [xi.detach() for xi in x[1]])
            else:
                x_detach = [xi.detach() for xi in x]
            one2one = self.forward_head(x_detach, **self.one2one)
            preds = {"one2many": preds, "one2one": one2one}
        if self.training:
            return preds
        y = self._inference(preds["one2one"] if self.end2end else preds)
        if self.end2end:
            y = self.postprocess(y.permute(0, 2, 1))
        return y if self.export else (y, preds)


class S1RoleDecoupledDetectionModel(DetectionModel):
    """S1 detector with decoupled RGB backbone and motion-presence head routing."""

    def __init__(
        self,
        cfg: str | dict[str, Any],
        ch: int = 3,
        nc: int = 1,
        verbose: bool = True,
        mode: str = "motion_cls",
        motion_width: int = 8,
    ) -> None:
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        if mode not in {"rgb", "late_both", "both", "g0", "motion_cls", "motion_reg"}:
            raise ValueError(f"Invalid mode: {mode}")
        self.mode = "late_both" if mode in {"g0", "both"} else mode

        detect_idx = len(self.model) - 1
        orig_detect = self.model[detect_idx]

        strides = tuple(int(stride) for stride in self.stride)
        if strides not in ((4, 8, 16), (8, 16, 32)):
            raise ValueError(f"Late fusion requires P234 or P345, got Detect strides {strides}")
        ch_tuple = tuple(head[0].conv.in_channels for head in orig_detect.cv2)

        # Replace detect head in-place; do not register as separate attribute to prevent duplicate state_dict keys
        self.model[detect_idx] = RoleDecoupledDetect(orig_detect, mode=self.mode)

        self.motion_fusion = MultiScaleMotionFusion(
            rgb_channels=ch_tuple, motion_width=motion_width, first_stride=strides[0],
        )

        self.yaml["role_decoupling"] = {
            "mode": self.mode,
            "motion_width": motion_width,
            "detect_sources": list(orig_detect.f),
        }

    @property
    def role_detect(self) -> RoleDecoupledDetect:
        return self.model[-1]

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        if x.shape[1] == 4:
            rgb = x[:, :3]
            motion = x[:, 3:4]
        elif x.shape[1] == 3:
            rgb = x
            motion = torch.zeros((x.shape[0], 1, x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype)
        else:
            raise ValueError(f"Expected RGB or RGB plus one residual plane, got {x.shape[1]} channels")

        detect_idx = len(self.model) - 1

        y = []
        cur_x = rgb
        for idx in range(detect_idx):
            m = self.model[idx]
            if m.f != -1:
                cur_x = y[m.f] if isinstance(m.f, int) else [cur_x if j == -1 else y[j] for j in m.f]
            cur_x = m(cur_x)
            y.append(cur_x if m.i in self.save else None)

        detect_sources = self.model[detect_idx].f
        f_rgb = [y[src] for src in detect_sources]

        if not hasattr(self, "motion_fusion") or self.mode == "rgb":
            return self.model[detect_idx](f_rgb)

        f_fused = self.motion_fusion(f_rgb, motion)
        out = self.model[detect_idx]((f_rgb, f_fused))
        return out
