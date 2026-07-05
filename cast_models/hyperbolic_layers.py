import torch
import torch.nn as nn


def _as_tensor(value, ref):
    return torch.as_tensor(value, dtype=ref.dtype, device=ref.device)


def safe_norm(x, dim=-1, keepdim=True, eps=1e-15):
    return torch.sqrt(torch.clamp(torch.sum(x * x, dim=dim, keepdim=keepdim), min=eps))


def project(x, c=1.0, eps=1e-5):
    c_t = _as_tensor(c, x)
    eps_t = _as_tensor(eps, x)
    sqrt_c = torch.sqrt(torch.clamp(c_t, min=eps_t))
    max_norm = (1.0 - eps_t) / sqrt_c
    norm = safe_norm(x, dim=-1, keepdim=True, eps=eps)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return x * scale


def expmap0(u, c=1.0, eps=1e-5):
    c_t = _as_tensor(c, u)
    eps_t = _as_tensor(eps, u)
    sqrt_c = torch.sqrt(torch.clamp(c_t, min=eps_t))
    u_norm = safe_norm(u, dim=-1, keepdim=True, eps=eps)
    gamma = torch.tanh(sqrt_c * u_norm) * u / torch.clamp(sqrt_c * u_norm, min=eps_t)
    return project(gamma, c=c, eps=eps)


def poincare_distance(x, y, c=1.0, eps=1e-5):
    x = project(x, c=c, eps=eps)
    y = project(y, c=c, eps=eps)
    c_t = _as_tensor(c, x)
    eps_t = _as_tensor(eps, x)
    sqrt_c = torch.sqrt(torch.clamp(c_t, min=eps_t))

    x2 = torch.sum(x * x, dim=-1, keepdim=True)
    y2 = torch.sum(y * y, dim=-1, keepdim=True).transpose(0, 1)
    diff2 = torch.sum((x.unsqueeze(1) - y.unsqueeze(0)) ** 2, dim=-1)
    denom = torch.clamp((1.0 - c_t * x2) * (1.0 - c_t * y2), min=eps_t)
    acosh_arg = 1.0 + 2.0 * c_t * diff2 / denom
    acosh_arg = torch.clamp(acosh_arg, min=1.0 + eps_t)
    return torch.acosh(acosh_arg) / sqrt_c


class PoincarePrototypeClassifier(nn.Module):
    def __init__(
        self,
        in_features,
        num_classes,
        hyp_dim=128,
        c=1.0,
        tau=0.1,
        dropout=0.0,
    ):
        super().__init__()
        self.c = c
        self.tau = tau
        self.proj = nn.Linear(in_features, hyp_dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.proto_tangent = nn.Parameter(torch.empty(num_classes, hyp_dim))
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.normal_(self.proto_tangent, mean=0.0, std=1e-3)

    def forward(self, x, return_embedding=False):
        tau = torch.clamp(_as_tensor(self.tau, x), min=_as_tensor(1e-6, x))
        z_tangent = self.proj(self.dropout(x))
        z = expmap0(z_tangent, c=self.c)
        prototypes = expmap0(self.proto_tangent.to(dtype=x.dtype), c=self.c)
        logits = -poincare_distance(z, prototypes, c=self.c) / tau
        if return_embedding:
            return logits, z, prototypes
        return logits
