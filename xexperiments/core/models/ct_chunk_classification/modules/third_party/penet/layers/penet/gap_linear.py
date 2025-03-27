import torch.nn as nn


class GAPLinear(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.1, pool_type='avg'):
        """Global average pooling (3D) followed by a linear layer.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels
        """
        super(GAPLinear, self).__init__()
        if pool_type == 'avg':
            self.gap_pool = nn.AdaptiveAvgPool3d(1)
        elif pool_type == 'max':
            self.gap_pool = nn.AdaptiveMaxPool3d(1)
        else:
            raise ValueError(f'Unsupported pool type: {pool_type}')
        self.fc = nn.Linear(in_channels, out_channels)
        self.fc.is_output_head = True
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        x = self.gap_pool(x)
        x = self.dropout(x.view(x.size(0), -1).contiguous())
        x = self.fc(x)

        return x
