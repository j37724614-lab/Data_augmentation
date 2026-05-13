import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
import argparse

class Residual(nn.Module):
    def __init__(self, in_channels, num_hiddens, num_residual_hiddens):
        super().__init__()
        self._block = nn.Sequential(
            nn.ReLU(True),
            nn.Conv1d(in_channels, num_residual_hiddens, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(True),
            nn.Conv1d(num_residual_hiddens, num_hiddens, kernel_size=1, stride=1, bias=False),
        )

    def forward(self, x):
        return x + self._block(x)

class ResidualStack(nn.Module):
    def __init__(self, in_channels, num_hiddens, num_residual_layers, num_residual_hiddens):
        super().__init__()
        self._layers = nn.ModuleList([
            Residual(in_channels, num_hiddens, num_residual_hiddens)
            for _ in range(num_residual_layers)
        ])

    def forward(self, x):
        for layer in self._layers:
            x = layer(x)
        return F.relu(x)

class Encoder(nn.Module):
    def __init__(self, in_channels, num_hiddens, num_residual_layers, num_residual_hiddens, embedding_dim, flow_dim):
        super().__init__()
        self.flow_dim= flow_dim
        # 下採樣 x4: N -> 50 -> 25
        self._conv_1 = nn.Conv1d(in_channels, num_hiddens // 2, kernel_size=4, stride=2, padding=1)
        self._conv_2 = nn.Conv1d(num_hiddens // 2, num_hiddens, kernel_size=4, stride=2, padding=1)
        self._conv_3 = nn.Conv1d(num_hiddens, num_hiddens, kernel_size=3, stride=1, padding=1)

        self._residual_stack = ResidualStack(
            in_channels=num_hiddens,
            num_hiddens=num_hiddens,
            num_residual_layers=num_residual_layers,
            num_residual_hiddens=num_residual_hiddens,
        )
        self._pre_vq_conv = nn.Conv1d(num_hiddens, embedding_dim, kernel_size=1, stride=1)

    def forward(self, inputs):
        x = inputs # -> [B, 10, T]

        x = self._conv_1(x)     # -> [B, H/2, T/2]
        x = F.relu(x)
        x = self._conv_2(x)     # -> [B, H, T/4]
        x = F.relu(x)
        x = self._conv_3(x)     # -> [B, H, T/4]
        x = self._residual_stack(x)
        x = self._pre_vq_conv(x)     # -> [B, H/2, T/2]
        z = F.interpolate(x, size=self.flow_dim, mode='linear', align_corners=True)  # -> [B, H/2, 300]
        return z

# sample code
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/benchpress.yaml")
    args = parser.parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    model = Encoder(
        in_channels=config["input_dim"],
        num_hiddens=config["vae"]["block_hidden_size"],
        num_residual_layers=config["vae"]["num_residual_layers"],
        num_residual_hiddens=config["vae"]["res_hidden_size"],
        embedding_dim=config["vae"]["embedding_dim"],
        flow_dim=config["flow_dim"]
    )
    with torch.no_grad():
        x = torch.randn(1, config["input_dim"], 100)
        z = model(x)
        print(z.shape) # [1, 64, 100]
        
    
