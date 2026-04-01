import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from transformers import AutoModel, AutoTokenizer


class BaseModel(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.device = config["device"]

    def forward(self, batch):
        raise NotImplementedError

    def save(self, path: str):
        torch.save(
            {
                "state_dict": self.state_dict(),
                "config": self.config,
            },
            path,
        )

    @classmethod
    def load(cls, path: str):
        checkpoint = torch.load(path, map_location="cpu")
        model = cls(checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        return model


class BaseLoss(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config

    def forward(self, batch):
        raise NotImplementedError


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.activation = torch.nn.LeakyReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        return x


class PositionEncodingTraining(nn.Module):
    def __init__(self, input_dim=1280, max_seq_len=1000, hidden_dim=768):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.position_embeddings = nn.Parameter(
            torch.zeros(1, max_seq_len + 1, hidden_dim)
        )
        self.cls_token = nn.Parameter(torch.ones(1, 1, hidden_dim))

    def forward(self, embeddings):
        batch_size = embeddings.shape[0]
        seq_len = embeddings.shape[1]
        assert (
            seq_len <= self.max_seq_len
        ), f"Sequence length {seq_len} exceeds maximum {self.max_seq_len}"
        embeddings = self.proj(embeddings)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        embeddings = torch.cat((cls_tokens, embeddings), dim=1)
        embeddings = embeddings + self.position_embeddings[:, : seq_len + 1, :]
        return embeddings


class VideoEncoder(nn.Module):
    def __init__(
        self,
        output_dim,
        nhead=8,
        dropout=0.1,
        activation="gelu",
        num_layers=2,
        hidden_dim=768,
    ):
        super(VideoEncoder, self).__init__()
        self.pos_encoder = PositionEncodingTraining(output_dim)
        encoder_layers = TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dropout=dropout,
            activation=activation,
        )
        self.src_mask = None
        self.transformer_encoder = TransformerEncoder(encoder_layers, num_layers)
        self.device = None

    def forward(self, embeddings, padding_mask):
        embeddings = self.pos_encoder(embeddings)
        cls_mask = torch.ones(
            padding_mask.shape[0], 1, dtype=torch.bool, device=padding_mask.device
        )
        padding_mask_with_cls = torch.cat([cls_mask, padding_mask], dim=1)  # [B, T+1]
        key_padding_mask = ~padding_mask_with_cls
        embeddings = embeddings.transpose(0, 1)
        self.device = embeddings.device
        output = self.transformer_encoder(
            embeddings, src_key_padding_mask=key_padding_mask
        )
        output = output.transpose(0, 1)
        mask = (
            padding_mask_with_cls.float()
            .unsqueeze(-1)
            .expand(output.size())
            .to(output.device)
        )
        output = output * mask
        avg_output = output.sum(dim=1) / mask.sum(dim=1)
        return output, avg_output


class AudioEncoder(nn.Module):
    def __init__(
        self, output_dim, nhead=8, dropout=0.1, activation="gelu", num_layers=2
    ):
        super(AudioEncoder, self).__init__()
        self.pos_encoder = PositionEncodingTraining(output_dim)
        encoder_layers = TransformerEncoderLayer(
            d_model=output_dim,
            nhead=nhead,
            dropout=dropout,
            activation=activation,
        )
        self.src_mask = None
        self.transformer_encoder = TransformerEncoder(encoder_layers, num_layers)
        self.device = None

    def forward(self, embeddings, padding_mask):
        embeddings = self.pos_encoder(embeddings)
        cls_mask = torch.ones(
            padding_mask.shape[0], 1, dtype=torch.bool, device=padding_mask.device
        )
        padding_mask_with_cls = torch.cat([cls_mask, padding_mask], dim=1)  # [B, T+1]
        key_padding_mask = ~padding_mask_with_cls
        embeddings = embeddings.transpose(0, 1)
        self.device = embeddings.device
        output = self.transformer_encoder(
            embeddings, src_key_padding_mask=key_padding_mask
        )
        output = output.transpose(0, 1)
        mask = (
            padding_mask_with_cls.float()
            .unsqueeze(-1)
            .expand(output.size())
            .to(output.device)
        )
        output = output * mask
        avg_output = output.sum(dim=1) / mask.sum(dim=1)
        return output, avg_output


class TextEncoder(nn.Module):
    def __init__(self, output_dim=1280):
        super(TextEncoder, self).__init__()
        self.model_path = "SamLowe/roberta-base-go_emotions"
        self.encoder = AutoModel.from_pretrained(self.model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)

    def forward(self, sentences):
        inputs = self.tokenizer(
            sentences,
            return_tensors="pt",
            max_length=512,
            truncation=True,
            padding=True,
        )
        attention_mask = inputs["attention_mask"]
        inputs = {k: v.to(self.encoder.device) for k, v in inputs.items()}
        outputs = self.encoder(**inputs).last_hidden_state
        mask = (
            attention_mask.float()
            .unsqueeze(-1)
            .expand(outputs.size())
            .to(outputs.device)
        )
        outputs = outputs * mask
        avg_outputs = outputs.sum(dim=1) / mask.sum(dim=1)
        return outputs, avg_outputs


class VideoToTextProjector(nn.Module):
    def __init__(self, in_dim: int = 768, out_dim: int = 768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 1024),
            nn.GELU(),
            nn.LayerNorm(1024),
            nn.Dropout(0.1),
            nn.Linear(1024, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class multi_ca(nn.Module):
    def __init__(self, hidden_dim, modal_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        dim_head = hidden_dim // num_heads
        self.scale = dim_head**-0.5

        self.to_q = nn.Linear(hidden_dim, hidden_dim, bias=False)  # shared!
        self.to_k_t = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.to_k_a = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.to_k_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.to_v_t = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.to_v_a = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.to_v_v = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def attention(self, q, k, v):
        dots = torch.einsum("bhid,bhjd->bhij", q, k) * self.scale
        attn = dots.softmax(dim=-1)
        return torch.einsum("bhij,bhjd->bhid", attn, v)

    def forward(self, B, audio, video, text):
        b, n, d = B.shape
        h = self.num_heads
        dh = d // h

        def reshape(x):
            return x.reshape(b, -1, h, dh).transpose(1, 2)

        q = reshape(self.to_q(B))  # shared Q

        out_t = self.attention(
            q, reshape(self.to_k_t(text)), reshape(self.to_v_t(text))
        )
        out_a = self.attention(
            q, reshape(self.to_k_a(audio)), reshape(self.to_v_a(audio))
        )
        out_v = self.attention(
            q, reshape(self.to_k_v(video)), reshape(self.to_v_v(video))
        )

        def unshape(x):
            return x.transpose(1, 2).reshape(b, n, d)

        out = B + unshape(out_t) + unshape(out_a) + unshape(out_v)
        out = self.norm1(out)
        out = self.norm2(out + self.ffn(out))
        return out


class transformer_layer(nn.Module):
    def __init__(self, hidden_dim, num_heads):
        super().__init__()
        self.sa = torch.nn.MultiheadAttention(
            hidden_dim, num_heads=num_heads, batch_first=True
        )
        self.layernorm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x):
        z, _ = self.sa(query=x, key=x, value=x)
        z = self.layernorm(x + z)
        return self.layernorm(z + self.ffn(z))


class HBF_layer(nn.Module):
    def __init__(self, modal_dim, hidden_dim, num_heads):
        super().__init__()
        self.transformerlayer = transformer_layer(modal_dim, num_heads)
        self.layernorm = nn.LayerNorm(hidden_dim)
        self.multi_ca = multi_ca(hidden_dim, modal_dim, num_heads)
        self.t2b = torch.nn.MultiheadAttention(
            modal_dim,
            num_heads=num_heads,
            kdim=hidden_dim,
            vdim=hidden_dim,
            batch_first=True,
        )
        self.a2b = torch.nn.MultiheadAttention(
            modal_dim,
            num_heads=num_heads,
            kdim=hidden_dim,
            vdim=hidden_dim,
            batch_first=True,
        )
        self.v2b = torch.nn.MultiheadAttention(
            modal_dim,
            num_heads=num_heads,
            kdim=hidden_dim,
            vdim=hidden_dim,
            batch_first=True,
        )

        self.ffna = nn.Linear(hidden_dim, hidden_dim)
        self.ffnv = nn.Linear(hidden_dim, hidden_dim)
        self.ffnt = nn.Linear(hidden_dim, hidden_dim)
        self.ffnh = nn.Linear(hidden_dim, hidden_dim)
        self.hidden_dim = hidden_dim
        self.modal_dim = modal_dim

    def forward(self, batch):
        H = batch["H"]
        audio = batch["audio"]
        video = batch["video"]
        text = batch["text"]

        B = self.transformerlayer(H)
        next_audio, _ = self.a2b(query=audio, key=B, value=B)
        next_video, _ = self.v2b(query=video, key=B, value=B)
        next_text, _ = self.t2b(query=text, key=B, value=B)

        next_audio = self.layernorm(audio + next_audio)
        next_video = self.layernorm(video + next_video)
        next_text = self.layernorm(text + next_text)

        next_audio = self.layernorm(self.ffna(next_audio) + next_audio)
        next_video = self.layernorm(self.ffnv(next_video) + next_video)
        next_text = self.layernorm(self.ffnt(next_text) + next_text)

        H = self.layernorm(self.multi_ca(B, video, audio, text) + B)
        H = self.layernorm(self.ffnh(H) + H)

        return {
            "H": H,
            "audio": next_audio,
            "video": next_video,
            "text": next_text,
        }


class LaplaceGating(nn.Module):
    """Laplace gating from FuseMoE: https://arxiv.org/pdf/2402.03226"""

    def __init__(self, d_model, num_experts, top_k):
        super().__init__()
        self.top_k = top_k
        self.W = nn.Parameter(torch.empty(d_model, num_experts))
        nn.init.kaiming_uniform_(self.W)

    def forward(self, x):
        diff = x.unsqueeze(-1) - self.W.unsqueeze(0)
        logits = -(diff**2).sum(dim=1)
        topk_logits, topk_idx = torch.topk(logits, self.top_k, dim=-1)
        weights = F.softmax(topk_logits, dim=-1)
        return weights, topk_idx, logits


class Expert(nn.Module):
    def __init__(self, d_model, d_hidden):
        super().__init__()
        self.expert = nn.Sequential(
            nn.Linear(d_model, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_model),
        )

    def forward(self, x):
        return self.expert(x)


def apply_experts(x, weights, idx, experts, num_experts, top_k):
    output = torch.zeros_like(x)
    for k in range(top_k):
        e_idx = idx[:, k]  # [N]
        weight = weights[:, k].unsqueeze(-1)  # [N, 1]
        for e in range(num_experts):
            mask = e_idx == e
            if mask.any():
                output[mask] += weight[mask] * experts[e](x[mask])
    return output


def entropy_loss(logits, lb_weight=0.01):
    probs = F.softmax(logits, dim=-1)
    avg = probs.mean(dim=0)
    h_mean = -(avg * (avg + 1e-8).log()).sum()
    h_per = -(probs * (probs + 1e-8).log()).sum(dim=-1).mean()
    return -(h_mean - h_per) * lb_weight


class JointMoE(nn.Module):
    def __init__(self, d_model, num_experts=8, top_k=2, d_hidden=None):
        super().__init__()
        d_hidden = d_hidden or d_model * 4
        self.top_k = top_k
        self.num_experts = num_experts
        self.gate = LaplaceGating(d_model, num_experts, top_k)
        self.experts = nn.ModuleList(
            [Expert(d_model, d_hidden) for _ in range(num_experts)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens):
        B, N, D = tokens.shape
        flat = tokens.reshape(B * N, D)

        weights, topk_idx, logits = self.gate(flat)
        out_flat = apply_experts(
            flat, weights, topk_idx, self.experts, self.num_experts, self.top_k
        )
        out = out_flat.reshape(B, N, D)
        out = self.norm(out + tokens)
        lb = entropy_loss(logits)
        return out, lb


class PerModalityMoE(nn.Module):
    def __init__(
        self, d_model, num_modalities=4, num_experts=4, top_k=2, d_hidden=None
    ):
        super().__init__()
        d_hidden = d_hidden or d_model * 4
        self.top_k = top_k
        self.num_experts = num_experts
        self.num_modalities = num_modalities

        self.gates = nn.ModuleList(
            [LaplaceGating(d_model, num_experts, top_k) for _ in range(num_modalities)]
        )
        self.experts = nn.ModuleList(
            [Expert(d_model, d_hidden) for _ in range(num_experts)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens):
        B, N, D = tokens.shape
        assert N == self.num_modalities

        out = torch.zeros_like(tokens)
        lb = torch.tensor(0.0, device=tokens.device)

        for m in range(self.num_modalities):
            x_m = tokens[:, m, :]

            W = self.gates[m].W
            diff = x_m.unsqueeze(-1) - W.unsqueeze(0)
            logits = -(diff**2).sum(dim=-2)
            topk_l, topk_idx = torch.topk(logits, self.top_k, dim=-1)
            weights = F.softmax(topk_l, dim=-1)

            out_m = apply_experts(
                x_m, weights, topk_idx, self.experts, self.num_experts, self.top_k
            )
            out[:, m, :] = out_m
            lb = lb + entropy_loss(logits)

        lb = lb / self.num_modalities
        out = self.norm(out + tokens)
        return out, lb


class DisjointMoE(nn.Module):
    def __init__(
        self, d_model, num_modalities=4, num_experts=4, top_k=2, d_hidden=None
    ):
        super().__init__()
        d_hidden = d_hidden or d_model * 4
        self.top_k = top_k
        self.num_experts = num_experts
        self.num_modalities = num_modalities

        self.gates = nn.ModuleList(
            [LaplaceGating(d_model, num_experts, top_k) for _ in range(num_modalities)]
        )
        self.experts = nn.ModuleList(
            [
                nn.ModuleList([Expert(d_model, d_hidden) for _ in range(num_experts)])
                for _ in range(num_modalities)
            ]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens):
        B, N, D = tokens.shape
        assert N == self.num_modalities

        out = torch.zeros_like(tokens)
        lb = torch.tensor(0.0, device=tokens.device)

        for m in range(self.num_modalities):
            x_m = tokens[:, m, :]

            W = self.gates[m].W
            diff = x_m.unsqueeze(-1) - W.unsqueeze(0)
            logits = -(diff**2).sum(dim=-2)
            topk_l, topk_idx = torch.topk(logits, self.top_k, dim=-1)
            weights = F.softmax(topk_l, dim=-1)

            out_m = apply_experts(
                x_m, weights, topk_idx, self.experts[m], self.num_experts, self.top_k
            )
            out[:, m, :] = out_m
            lb = lb + entropy_loss(logits)

        lb = lb / self.num_modalities
        out = self.norm(out + tokens)
        return out, lb


class MOEFusion(nn.Module):
    def __init__(self, d_model, moe_type="per_modality", num_experts=8, top_k=2):
        super().__init__()
        if moe_type == "joint":
            self.moe = JointMoE(d_model, num_experts, top_k)
        elif moe_type == "per_modality":
            self.moe = PerModalityMoE(d_model, 4, num_experts, top_k)
        elif moe_type == "disjoint":
            self.moe = DisjointMoE(d_model, 4, num_experts, top_k)

    def forward(self, H, audio, video, text):
        tokens = torch.stack([H, audio, video, text], dim=1)
        tokens, lb_loss = self.moe(tokens)
        merged = tokens.reshape(tokens.shape[0], -1)
        return merged, lb_loss


class DashFusion(BaseModel):
    def __init__(self, config):
        super().__init__(config)
        audio_dim = config["audio_dim"]
        video_dim = config["video_dim"]
        text_dim = config["text_dim"]
        hidden_dim = text_dim
        ta_num_heads = config["temporal_alignment_block"]["num_heads"]
        hbf_num_heads = config["hbf"]["num_heads"]
        count_hbf_blocks = config["count_hbf_blocks"]
        self.num_classes = config["num_classes"]
        self.moe_type = config.get("moe_type", None)
        self.n_personality = config.get("n_personality", 6)

        self.audio_encoder = AudioEncoder(audio_dim)
        self.video_encoder = VideoEncoder(video_dim)
        self.text_encoder = VideoToTextProjector()

        self.project_audio = nn.Linear(audio_dim, hidden_dim)
        self.project_video = nn.Linear(video_dim, hidden_dim)

        self.a2t = torch.nn.MultiheadAttention(
            hidden_dim, num_heads=ta_num_heads, batch_first=True
        )
        self.v2t = torch.nn.MultiheadAttention(
            hidden_dim, num_heads=ta_num_heads, batch_first=True
        )

        self.hbf_layers = nn.ModuleList(
            [
                HBF_layer(hidden_dim, hidden_dim, hbf_num_heads)
                for i in range(count_hbf_blocks)
            ]
        )

        if self.moe_type is None:
            self.moe = nn.Identity()
        else:
            self.moe = MOEFusion(hidden_dim, self.moe_type)

    def forward(self, batch):
        video = batch["face"]
        audio_features = batch["audio_embeddings"]

        audio_features, avg_audio_features = self.audio_encoder(
            audio_features, batch["audio_padding_mask"]
        )
        video_features, avg_video_features = self.video_encoder(
            video, batch["face_padding_mask"]
        )
        text_features = self.text_encoder(video_features)
        avg_text_features = torch.mean(text_features, dim=1)
        text_features = text_features.to(self.device)
        avg_text_features = avg_text_features.to(self.device)

        text_features, video_features = video_features, text_features
        text_features_copy = text_features.clone()
        video_features_copy = video_features.clone()

        audio_text_aligned_features, _ = self.a2t(
            query=text_features, key=audio_features, value=audio_features
        )
        video_text_aligned_features, _ = self.v2t(
            query=text_features, key=video_features, value=video_features
        )
        text_aligned_features = (
            audio_text_aligned_features + video_text_aligned_features + text_features
        )

        inp = {
            "H": text_aligned_features,
            "audio": audio_features,
            "video": video_features,
            "text": text_features,
        }

        for layer in self.hbf_layers:
            inp = layer(inp)

        H = inp["H"]
        audio = inp["audio"]
        video = inp["video"]
        text = inp["text"]

        merged_tokens = torch.cat(
            (H[:, 1:], audio[:, 1:], video[:, 1:], text[:, 1:]), dim=-1
        )
        return merged_tokens
