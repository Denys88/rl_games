import torch
import torch.distributions as distr
import torch.nn.functional as F

class CategoricalMaskedNaive(torch.distributions.Categorical):
    def __init__(self, probs=None, logits=None, validate_args=None, masks=None):
        self.masks = masks
        if self.masks is None:
            super(CategoricalMasked, self).__init__(probs, logits, validate_args)
        else:
            inf_mask = torch.log(masks.float())
            logits = logits + inf_mask
            super(CategoricalMasked, self).__init__(probs, logits, validate_args)
    
    def entropy(self):
        if self.masks is None:
            return super(CategoricalMasked, self).entropy()
        p_log_p = self.logits * self.probs
        p_log_p[p_log_p != p_log_p] = 0
        return -p_log_p.sum(-1)


class CategoricalMasked(torch.distributions.Categorical):
    def __init__(self, probs=None, logits=None, validate_args=None, masks=None):
        self.masks = masks
        if masks is None:
            super(CategoricalMasked, self).__init__(probs, logits, validate_args)
        else:
            self.device = self.masks.device
            # Keep the mask sentinel finite and probability arithmetic in fp32 for half heads.
            if logits.dtype in (torch.float16, torch.bfloat16):
                logits = logits.float()
            logits = torch.where(self.masks, logits, torch.tensor(-1e+8).to(self.device))
            super(CategoricalMasked, self).__init__(probs, logits, validate_args)
    
    def rsample(self):
        u = torch.distributions.Uniform(low=torch.zeros_like(self.logits, device = self.logits.device), high=torch.ones_like(self.logits, device = self.logits.device)).sample()
        #print(u.size(), self.logits.size())
        rand_logits = self.logits -(-u.log()).log()
        return torch.max(rand_logits, axis=-1)[1]

    def entropy(self):
        if self.masks is None:
            return super(CategoricalMasked, self).entropy()
        p_log_p = self.logits * self.probs
        p_log_p = torch.where(self.masks, p_log_p, torch.tensor(0.0).to(self.device))
        return -p_log_p.sum(-1)


class OneHotDist(distr.one_hot_categorical.OneHotCategoricalStraightThrough):

  def __init__(self, logits=None, probs=None, unimix_ratio=0.0):
    if logits is not None and probs is None and unimix_ratio > 0.0:
      probs = F.softmax(logits, dim=-1)
      probs = probs * (1.0-unimix_ratio) + unimix_ratio / probs.shape[-1]
      logits = None
    super().__init__(logits=logits, probs=probs)

  def mode(self):
    _mode = F.one_hot(torch.argmax(super().logits, axis=-1), super().logits.shape[-1])
    return _mode.detach() + super().logits - super().logits.detach()



class TwoHotDist(distr.one_hot_categorical.OneHotCategorical):

  def __init__(self, logits=None, probs=None, min_space=-20.0, max_space=20.0, unimix_ratio=0.0):
    if logits is not None and probs is None and unimix_ratio > 0.0:
      probs = F.softmax(logits, dim=-1)
      probs = probs * (1.0-unimix_ratio) + unimix_ratio / probs.shape[-1]
      logits = None
    super().__init__(logits=logits, probs=probs)

    self.buckets = torch.linspace(min_space, max_space, steps=self.event_shape[0],
                                  device=self.logits.device, dtype=self.logits.dtype)
    self.width = (self.buckets[-1] - self.buckets[0]) / (len(self.buckets) - 1)

  def mode(self):
    _mode = super().probs * self.buckets
    res = torch.sum(_mode, dim=-1, keepdim=True)
    return res

  def log_prob(self, x):
    x = ((x - self.buckets[0]) / self.width).clamp(0, len(self.buckets) - 1)

    lower_indices = (x).to(torch.int64)
    lower_indices = torch.clip(lower_indices, min=0, max=len(self.buckets)-2)
    
    upper_weight = x - lower_indices
    lower_weight = 1 - upper_weight

    # Broadcast the batch dimensions just as Categorical.log_prob does.
    lower, _ = torch.broadcast_tensors(lower_indices.squeeze(1), self.logits[..., 0])
    indices = torch.stack((lower, lower + 1), dim=-1)
    logits = self.logits.expand(*lower.shape, -1)
    lower_log_prob, upper_log_prob = logits.gather(-1, indices).split(1, dim=-1)

    return lower_weight * lower_log_prob + upper_weight * upper_log_prob
  


