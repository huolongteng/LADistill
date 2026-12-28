import math
import torch
from torch import nn
import torch.nn.functional as F


class OnlineLoRA(nn.Module):
    """Additive adapter retains the entire frozen original q/v projection."""
    def __init__(self, original, rank=32, alpha=64):
        super().__init__()
        self.original = original
        self.original.requires_grad_(False)
        weight = original.weight
        self.online_A = nn.Parameter(torch.empty(rank, original.in_features, device=weight.device, dtype=torch.float32))
        self.online_B = nn.Parameter(torch.zeros(original.out_features, rank, device=weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.online_A, a=math.sqrt(5))
        self.scale = alpha/rank

    def forward(self, x):
        return self.original(x) + F.linear(F.linear(x, self.online_A.to(x.dtype)), self.online_B.to(x.dtype))*self.scale


def attach_online(model):
    selected = [(name, module) for name, module in model.named_modules()
                if name.endswith(('.q_proj', '.v_proj')) and '.language_model.' in name]
    assert selected, 'No text q/v projections found'
    for name, module in selected:
        parent, attr = name.rsplit('.',1)
        setattr(model.get_submodule(parent), attr, OnlineLoRA(module))
    parameters = {name:p for name,p in model.named_parameters() if p.requires_grad}
    assert parameters and all(name.endswith(('.online_A','.online_B')) for name in parameters)
    return parameters


def objectives(student_logits, teacher_logits, labels, temperature=2., alpha=.5):
    s = student_logits.float()/temperature
    t = teacher_logits.float()/temperature
    student = F.kl_div(s.log_softmax(-1),t.detach().softmax(-1),reduction='batchmean')*temperature**2
    feedback = F.kl_div(t.log_softmax(-1),s.detach().softmax(-1),reduction='batchmean')*temperature**2
    ce = F.cross_entropy(teacher_logits.float(), labels)
    return student, alpha*feedback+(1-alpha)*ce
