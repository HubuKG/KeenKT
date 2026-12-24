"""Optional residual features for past practice, computed on the model's device."""
import torch
from torch import nn


class CausalHistory(nn.Module):
    """Project overall and same-concept practice into the mastery mean stream.

    All reductions are over *keys* admitted by the same mask as the Transformer.
    No total sequence length, student ID, current response or future responses
    are available to this block.
    """

    def __init__(self, d_model):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(18, 64),
            nn.SiLU(),
            nn.Linear(64, d_model),
        )

    @staticmethod
    def features(concepts, responses, allowed):
        steps = torch.arange(concepts.size(1), device=concepts.device, dtype=torch.float32)
        distance = (steps[:, None] - steps).clamp_min(0)
        decay = torch.exp(-0.3 * distance)
        signed = (2 * responses.float() - 1).unsqueeze(-1)
        with_prior = torch.nn.functional.pad(signed.squeeze(-1), (1, 0))
        same = concepts[:, :, None] == concepts[:, None, :]
        features = []
        for visible in (allowed, allowed & same):
            weights = visible.float()
            count = weights.sum(-1)
            balance = torch.bmm(weights, signed).squeeze(-1)
            correct = (count + balance) * 0.5
            wrong = (count - balance) * 0.5
            recent = weights * decay
            recent_balance = torch.bmm(recent, signed).squeeze(-1)
            latest = (weights * (steps + 1)).amax(-1)
            last_answer = with_prior.gather(1, latest.long())
            known = (count > 0).float()
            features.extend((
                known, balance / (count + 2),
                torch.log1p(count), torch.log1p(correct), torch.log1p(wrong),
                recent_balance / recent.sum(-1).clamp_min(1e-6),
                last_answer * known, known / (steps + 1 - latest).clamp_min(1),
                (wrong == 0).float() * known,
            ))
        return torch.stack(features, dim=-1)

    def forward(self, concepts, responses, history_mask):
        features = self.features(concepts, responses, history_mask[:, 0])
        return self.projection(features)
