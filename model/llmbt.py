from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoConfig


class ConvBlock1D(nn.Module):
    """
    1D Residual Convolutional Block:
    (Conv1D -> GroupNorm -> SiLU) x 2 + Residual
    """
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8):
        super().__init__()
        num_groups = min(groups, out_ch)

        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=5, padding=2, bias=True),
            nn.GroupNorm(num_groups=num_groups, num_channels=out_ch),
            nn.SiLU(inplace=True),

            nn.Conv1d(out_ch, out_ch, kernel_size=5, padding=2, bias=True),
            nn.GroupNorm(num_groups=num_groups, num_channels=out_ch),
        )

        self.residual = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        res = self.residual(x)
        return self.act(out + res)


class Down1D(nn.Module):
    """Downsample by 2 using stride conv, then conv block"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.down = nn.Conv1d(in_ch, out_ch, kernel_size=5, stride=2, padding=2)
        self.block = ConvBlock1D(out_ch, out_ch)

    def forward(self, x):
        return self.block(self.down(x))


class Up1D(nn.Module):
    """Upsample by 2 using transposed conv, concat skip, then conv block"""
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose1d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)
        self.block = ConvBlock1D(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.size(-1) != skip.size(-1):
            T = min(x.size(-1), skip.size(-1))
            x = x[..., :T]
            skip = skip[..., :T]
        x = torch.cat([x, skip], dim=1)
        return self.block(x)


class UNet1D_QwenBottleneck(nn.Module):
    """
    Input:  [B, 1, L]
    Output: [B, 1, L]
    """
    def __init__(
        self,
        model_path,
        base_ch=32,
        llm_mode="pretrained",
    ):
        super().__init__()
        model_path = Path(model_path)

        assert llm_mode in ("pretrained", "random", "finetune"), \
            f"llm_mode must be pretrained/random/finetune, got {llm_mode}"

        if llm_mode == "pretrained":
            llm = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
                local_files_only=True,
            )
            self.llm = llm
            self.llm.eval()
            for p in self.llm.parameters():
                p.requires_grad = False

        elif llm_mode == "random":
            config = AutoConfig.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True,
            )
            llm = AutoModelForCausalLM.from_config(
                config,
                trust_remote_code=True,
            )
            llm = llm.to(dtype=torch.float16)
            if torch.cuda.is_available():
                llm = llm.to("cuda")
            self.llm = llm
            self.llm.eval()
            for p in self.llm.parameters():
                p.requires_grad = False

        else:
            llm = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float32,
                trust_remote_code=True,
                local_files_only=True,
            )
            self.llm = llm
            self.llm.train()
            for p in self.llm.parameters():
                p.requires_grad = True

        self.backbone = self.llm.model
        d_model = self.llm.config.hidden_size

        self.enc0 = ConvBlock1D(1, base_ch)
        self.down1 = Down1D(base_ch, base_ch * 2)
        self.down2 = Down1D(base_ch * 2, base_ch * 4)
        self.down3 = Down1D(base_ch * 4, base_ch * 8)

        self.to_llm = nn.Conv1d(base_ch * 8, d_model, kernel_size=1)
        self.from_llm = nn.Conv1d(d_model, base_ch * 8, kernel_size=1)

        self.in_ln = nn.LayerNorm(d_model)
        self.out_ln = nn.LayerNorm(d_model)

        self.up3 = Up1D(base_ch * 8, base_ch * 4, base_ch * 4)
        self.up2 = Up1D(base_ch * 4, base_ch * 2, base_ch * 2)
        self.up1 = Up1D(base_ch * 2, base_ch, base_ch)
        self.out = nn.Conv1d(base_ch, 1, kernel_size=1)

    def forward(self, x):
        x = x.float()
        s0 = self.enc0(x)
        s1 = self.down1(s0)
        s2 = self.down2(s1)
        b = self.down3(s2)

        llm_device = next(self.backbone.parameters()).device
        llm_dtype = next(self.backbone.parameters()).dtype

        b_llm_in = self.to_llm(b.to(device=llm_device, dtype=torch.float32))
        b_llm_in = b_llm_in.to(dtype=llm_dtype)

        emb = b_llm_in.permute(0, 2, 1).contiguous()
        emb = self.in_ln(emb)

        attn_mask = torch.ones((emb.size(0), emb.size(1)), device=llm_device, dtype=torch.long)

        out = self.llm(
            inputs_embeds=emb,
            attention_mask=attn_mask,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        h = out.hidden_states[-1]
        h = self.out_ln(h)

        h = h.permute(0, 2, 1).contiguous()
        h = self.from_llm(h)

        h = h.to(device=x.device, dtype=torch.float32)

        d2 = self.up3(h, s2)
        d1 = self.up2(d2, s1)
        d0 = self.up1(d1, s0)
        y_hat = self.out(d0)
        return y_hat
