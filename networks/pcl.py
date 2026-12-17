# networks/pcl.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class pcl(nn.Module):

    def __init__(self, proj_dim: int = 128, tau: float = 0.2, conf_th: float = 0.60):
        super().__init__()
        self.proj_dim = int(proj_dim)
        self.tau = float(tau)
        self.conf_th = float(conf_th)

        # lazy init
        self._in_c = None
        self.row_proj = None   # C -> D projection head for contrastive space

    def _build_if_needed(self, c: int, device):
        if self._in_c is None:
            self._in_c = c
            self.row_proj = nn.Sequential(
                nn.Linear(c, self.proj_dim),
                nn.ReLU(inplace=True),
                nn.Linear(self.proj_dim, self.proj_dim),
            ).to(device)

    @torch.no_grad()
    def _pseudo_and_mask(self, logits: torch.Tensor):
        prob = logits.softmax(dim=1)          # [B,N]
        conf, pseudo = prob.max(dim=1)        # [B], [B]
        mask = (conf >= self.conf_th).float() # [B]
        return pseudo, mask

    def _xsample_loss(self, pos_embeds: torch.Tensor, neg_embeds: torch.Tensor) -> torch.Tensor:

        B, P, D = pos_embeds.shape
        M = neg_embeds.shape[1]
        assert P >= 2, "Need at least two positives per sample."

        # Normalize
        pos = F.normalize(pos_embeds, dim=-1)     # [B,P,D]
        neg = F.normalize(neg_embeds, dim=-1)     # [B,M,D]

        # Similarities (cosine / tau)
        # sim_pp[b,i,j] = <pos_i, pos_j> / tau
        sim_pp = torch.einsum('bpd,bqd->bpq', pos, pos) / self.tau    # [B,P,P]
        # sim_pn[b,i,k] = <pos_i, neg_k> / tau
        sim_pn = torch.einsum('bpd,bmd->bpm', pos, neg) / self.tau    # [B,P,M]

        # Remove self-similarity on diagonal for numerator
        eye = torch.eye(P, device=pos.device, dtype=torch.bool).unsqueeze(0)  # [1,P,P]
        exp_pp = torch.exp(sim_pp.masked_fill(eye, float('-inf')))            # [B,P,P]
        exp_pn = torch.exp(sim_pn)                                            # [B,P,M]

        numer = exp_pp.sum(dim=-1)                             # [B,P]
        denom = numer + exp_pn.sum(dim=-1)                     # [B,P]

        loss_per_anchor = -torch.log(
            numer.clamp_min(1e-12) / denom.clamp_min(1e-12)
        )                                                       # [B,P]
        loss_per_sample = loss_per_anchor.mean(dim=1)           # [B]
        return loss_per_sample.mean()                           # scalar

    def forward(self, logits: torch.Tensor, groups: tuple[torch.Tensor, torch.Tensor, torch.Tensor]):
        assert logits.dim() == 2, "logits must be [B,N]"
        B, N = logits.shape
        g1, g2, g3 = groups
        assert g1.dim()==2 and g2.dim()==2 and g3.dim()==2
        assert g1.shape == g2.shape == g3.shape and g1.shape[0] == B * N

        C = g1.shape[1]
        device = logits.device
        self._build_if_needed(C, device)

        # pseudo labels + mask
        with torch.no_grad():
            pseudo, mask = self._pseudo_and_mask(logits)  # [B], [B]

        valid = int(mask.sum().item())
        if valid == 0:
            # No high-confidence samples: return 0 so it won't disturb the total loss
            return logits.new_zeros([])

        # reshape to [B,N,C]
        g1 = g1.view(B, N, C)
        g2 = g2.view(B, N, C)
        g3 = g3.view(B, N, C)

        # row1, row2 are candidate-invariant: take column 0
        r1 = g1[:, 0, :]    # [B,C]
        r2 = g2[:, 0, :]    # [B,C]

        # row3: positive (pseudo) and negatives (others)
        idx = pseudo.view(B, 1, 1).expand(-1, 1, C)           # [B,1,C]
        r3_pos = torch.gather(g3, dim=1, index=idx).squeeze(1)  # [B,C]

        # negatives: mask out pseudo index
        all_idx = torch.arange(N, device=device).view(1, N)
        neg_mask = (all_idx != pseudo.view(B, 1))             # [B,N]
        r3_neg = g3[neg_mask].view(B, N - 1, C)               # [B,N-1,C]

        # project to contrastive space
        p1 = self.row_proj(r1)          # [B,D]
        p2 = self.row_proj(r2)          # [B,D]
        p3 = self.row_proj(r3_pos)      # [B,D]
        n  = self.row_proj(r3_neg)      # [B,N-1,D]

        pos_embeds = torch.stack([p1, p2, p3], dim=1)  # [B,3,D]
        neg_embeds = n                                 # [B,7,D]

        # X-Sample loss
        loss_all = self._xsample_loss(pos_embeds, neg_embeds)

        # Light weighting by mask (keep API behavior): scale when valid < B
        loss = loss_all * (mask.mean() if valid < B else 1.0)
        return loss
