import torch
from torch import nn
from torch.nn import functional as F


MODES = ('ihc_only', 'mri_only', 'fusion')
IHC_DIM = 512
MRI_DIM = 1120


class BranchNorm(nn.Module):
    """Normalize branch magnitude with a learned scalar."""
    def __init__(self, hidden_dim=256, target_norm=1.0, eps=1e-8):
        super().__init__()
        self.target_norm = target_norm
        self.scale = nn.Parameter(torch.ones(1))
        self.eps = eps

    def forward(self, x):
        norm = x.norm(dim=-1, keepdim=True).clamp(min=self.eps)
        return self.target_norm * (x / norm) * self.scale


class GatedAttentionMIL(nn.Module):
    """Aggregate a variable-length bag of projected patches via gated attention."""

    def __init__(self, input_dim=512, hidden_dim=256,
                 attention_dim=128, dropout=0.1):
        super().__init__()

        self.projector = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.attention_V = nn.Sequential(
            nn.Linear(hidden_dim, attention_dim),
            nn.Tanh(),
        )
        self.attention_U = nn.Sequential(
            nn.Linear(hidden_dim, attention_dim),
            nn.Sigmoid(),
        )
        self.attention_W = nn.Linear(attention_dim, 1)

    def forward(self, x, mask=None):
        """Return slide embeddings and patch attention weights."""
        h = self.projector(x)  # (B, N, hidden_dim)


        a_v = self.attention_V(h)       # (B, N, attn_dim)
        a_u = self.attention_U(h)       # (B, N, attn_dim)
        a = self.attention_W(a_v * a_u)  # (B, N, 1)


        if mask is not None:
            a = a.masked_fill(~mask.unsqueeze(-1), float('-inf'))

        attn = F.softmax(a, dim=1)  # (B, N, 1)


        if mask is not None and not mask.all():
            attn = attn.masked_fill(attn.isnan(), 0.0)


        repr_vec = (attn * h).sum(dim=1)  # (B, hidden_dim)

        return repr_vec, attn.squeeze(-1)


class TriadEncoder(nn.Module):
    """Encode the pooled Triad vector with a regularized MLP."""
    def __init__(self, input_dim=1120, hidden_dim=256, dropout=0.7, use_in_gn=False):
        super().__init__()
        self.use_in_gn = use_in_gn
        bottleneck = 64

        if use_in_gn:

            self.input_norm = nn.InstanceNorm1d(1, affine=True)
            # Block 1: 1120 → 64
            self.fc1 = nn.Linear(input_dim, bottleneck)
            self.gn1 = nn.GroupNorm(num_groups=8, num_channels=bottleneck)
            self.drop1 = nn.Dropout(dropout)
            # Block 2: 64 → 256
            self.fc2 = nn.Linear(bottleneck, hidden_dim)
            self.gn2 = nn.GroupNorm(num_groups=16, num_channels=hidden_dim)
            self.drop2 = nn.Dropout(dropout)
        else:
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, bottleneck),
                nn.LayerNorm(bottleneck),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(bottleneck, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

    def forward(self, x):
        """
        Args:
            x: (B, 1120)
        Returns:
            repr: (B, hidden_dim)
            None: placeholder for attention weights (interface compatibility)
        """
        if self.use_in_gn:

            x = x.unsqueeze(1)                          # (B, 1, 1120)
            x = self.input_norm(x)                      # per-sample z-score
            x = x.squeeze(1)                            # (B, 1120)
            # Block 1
            x = self.fc1(x)                             # (B, 64)
            x = self.gn1(x.unsqueeze(-1)).squeeze(-1)   # GroupNorm(8, 64)
            x = F.gelu(x)
            x = self.drop1(x)
            # Block 2
            x = self.fc2(x)                             # (B, 256)
            x = self.gn2(x.unsqueeze(-1)).squeeze(-1)   # GroupNorm(16, 256)
            x = F.gelu(x)
            x = self.drop2(x)
            return x, None
        else:
            return self.encoder(x), None


class GatedFusion(nn.Module):
    """Learn a scalar gate on the pathology and MRI representations."""
    def __init__(self, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, ihc_repr, mri_repr):
        """Return the fused representation and pathology weight."""
        gate = self.gate_net(torch.cat([ihc_repr, mri_repr], dim=-1))  # (B, 1)
        fused = gate * ihc_repr + (1 - gate) * mri_repr  # (B, hidden_dim)
        return fused, gate.squeeze(-1)


class SelfAttentionFusion(nn.Module):
    """Fuse two modality tokens with self-attention."""
    def __init__(self, hidden_dim=256, proj_dim=64, num_heads=2, dropout=0.1):
        super().__init__()
        self.proj_ihc = nn.Linear(hidden_dim, proj_dim)
        self.proj_mri = nn.Linear(hidden_dim, proj_dim)
        self.attn = nn.MultiheadAttention(
            proj_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(proj_dim)
        self.out = nn.Sequential(
            nn.Linear(proj_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, ihc_repr, mri_repr):
        ihc_p = self.proj_ihc(ihc_repr).unsqueeze(1)  # (B, 1, proj_dim)
        mri_p = self.proj_mri(mri_repr).unsqueeze(1)  # (B, 1, proj_dim)
        tokens = torch.cat([ihc_p, mri_p], dim=1)     # (B, 2, proj_dim)
        out, attn_w = self.attn(tokens, tokens, tokens)
        out = self.norm(out + tokens)                  # residual + LN
        fused = self.out(out.reshape(out.size(0), -1)) # (B, hidden_dim)
        return fused, attn_w


class BilinearFusion(nn.Module):
    """Fuse modality representations through low-rank bilinear interaction."""
    def __init__(self, hidden_dim=256, rank=32, dropout=0.3):
        super().__init__()
        self.U = nn.Linear(hidden_dim, rank, bias=False)
        self.V = nn.Linear(hidden_dim, rank, bias=False)
        self.out = nn.Sequential(
            nn.Linear(rank, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, ihc_repr, mri_repr):
        fused = self.out(self.U(ihc_repr) * self.V(mri_repr))  # (B, hidden_dim)
        return fused, None


class FiLMFusion(nn.Module):
    """Modulate the modality representations with feature-wise affine transforms."""
    def __init__(self, hidden_dim=256, dropout=0.3):
        super().__init__()

        self.gamma_ihc = nn.Linear(hidden_dim, hidden_dim)
        self.beta_ihc = nn.Linear(hidden_dim, hidden_dim)

        self.gamma_mri = nn.Linear(hidden_dim, hidden_dim)
        self.beta_mri = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, ihc_repr, mri_repr):
        ihc_mod = self.gamma_ihc(mri_repr) * ihc_repr + self.beta_ihc(mri_repr)
        mri_mod = self.gamma_mri(ihc_repr) * mri_repr + self.beta_mri(ihc_repr)
        fused = self.out((ihc_mod + mri_mod) / 2)  # (B, hidden_dim)
        return fused, None


class HER2FusionModel(nn.Module):
    """Classify a CONCH patch bag, a Triad vector, or both modalities."""

    def __init__(self, mode='fusion', ihc_dim=IHC_DIM, mri_dim=MRI_DIM,
                 hidden_dim=256, attention_dim=128, branch_dropout=0.1,
                 fusion_dropout=0.5, fusion_method='gated', mri_encoder='triad',
                 use_in_gn=False):
        super().__init__()
        if mode not in MODES or mri_encoder != 'triad':
            raise ValueError('Expected a supported modality and the Triad MRI encoder')
        self.mode = mode
        self.fusion_method = fusion_method
        if mode != 'mri_only':
            self.ihc_branch = GatedAttentionMIL(ihc_dim, hidden_dim, attention_dim, branch_dropout)
            self.ihc_head_norm = BranchNorm(hidden_dim)
        if mode != 'ihc_only':
            self.mri_branch = TriadEncoder(mri_dim, hidden_dim, use_in_gn=use_in_gn)
            self.mri_head_norm = BranchNorm(hidden_dim)
        width = hidden_dim
        if mode == 'fusion':
            if fusion_method == 'concat':
                width *= 2
            else:
                fusion_types = {
                    'gated': GatedFusion, 'sa': SelfAttentionFusion,
                    'bilinear': BilinearFusion, 'film': FiLMFusion,
                }
                self.fusion_module = fusion_types[fusion_method](hidden_dim=hidden_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU(),
            nn.Dropout(fusion_dropout), nn.Linear(128, 1),
        )

    def forward(self, ihc=None, mask=None, mri=None, *, return_attention=False):
        attention = None
        if self.mode == 'ihc_only':
            pathology, attention = self.ihc_branch(ihc, mask)
            features = self.ihc_head_norm(pathology)
        elif self.mode == 'mri_only':
            features = self.mri_head_norm(self.mri_branch(mri)[0])
        else:
            pathology, attention = self.ihc_branch(ihc, mask)
            pathology = self.ihc_head_norm(pathology)
            radiology = self.mri_head_norm(self.mri_branch(mri)[0])
            if self.fusion_method == 'concat':
                features = torch.cat((pathology, radiology), dim=-1)
            else:
                features = self.fusion_module(pathology, radiology)[0]
        logits = self.classifier(features).squeeze(-1)
        return (logits, attention) if return_attention else logits
