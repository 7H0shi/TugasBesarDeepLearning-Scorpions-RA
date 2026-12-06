import logging
import torch
import torch.nn as nn


class BaseModel(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.hparams = kwargs

    def save_hyperparameters(self, ignore=()):
        self.hparams = {k: v for k, v in self.hparams.items() if k not in ignore}
        for key, value in self.hparams.items():
            setattr(self, key, value)

    def save_model(self, path):
        torch.save(self.state_dict(), path)

    def load_model(self, path, device="cpu"):
        self.load_state_dict(torch.load(path, map_location=device))
        self.to(device)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_count(self):
        return {name: param.numel() for name, param in self.named_parameters()}

    def log_parameters(self, logger=None):
        if logger is None:
            logger = logging.getLogger(__name__)
        logger.info("Total trainable parameters: %d", self.count_parameters())
