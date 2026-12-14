import torch
import torch.nn as nn
from torchvision.models import ResNet34_Weights, resnet34


def make_backend(channels):
    layers = []
    in_channels = 256
    for out_channels, dilation in zip(channels, (1, 2, 4, 2, 1, 1)):
        layers.extend([
            nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation),
            nn.ReLU(inplace=True),
        ])
        in_channels = out_channels
    return nn.Sequential(*layers)


class HER2CSRNet(nn.Module):

    def __init__(self, out_ch=1, pretrained=False):
        super().__init__()
        model = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        self.frontend = nn.Sequential(
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool,
            model.layer1,
            model.layer2,
            model.layer3
        )
        self.backend_feat = [256, 256, 256, 128, 128, 64]
        self.backend = make_backend(self.backend_feat)
        self.last_layer = nn.Sequential(
            nn.ConvTranspose2d(64, 64, 4, stride=2, padding=1, output_padding=0, bias=True),
            nn.BatchNorm2d(64, momentum=0.01),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1, output_padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1, output_padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, out_ch, 4, stride=2, padding=1, output_padding=0, bias=True)
        )
        self.activation = nn.Sigmoid()
        self._initialize_weights()

    def forward(self, x, return_logits=False):
        x = self.frontend(x)
        x = self.backend(x)
        x = self.last_layer(x)
        result = self.activation(x)
        if return_logits:
            return result, x
        return result

    def _initialize_weights(self):
        for name, module in self.named_modules():
            if "frontend" in name:
                continue
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)


def load_weights(model, path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    state = checkpoint.get('state_dict', checkpoint)
    state = {name.removeprefix('module.'): value for name, value in state.items()}
    model.load_state_dict(state)
