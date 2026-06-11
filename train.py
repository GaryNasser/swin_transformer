"""
Swin Transformer Implementation

Reference:
    Original paper: "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"
    by Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo.

    Implementation inspired by: https://medium.com/@ovularslan/swin-transformer-in-depth-architecture-and-pytorch-implementation-a11e44d65aef
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm


def compute_attn_mask(image_size, window_size, shift_size):
    """Generate attention mask for shifted window to prevent cross-window attention.

    Args:
        image_size (tuple): Height and width of the feature map (H, W).
        window_size (int): Size of each window.
        shift_size (int): Shift size for the window.

    Returns:
        torch.Tensor: Attention mask of shape (nW, M*M, M*M).
    """
    H, W = image_size
    img_mask = torch.zeros(H, W)

    h_slice = (slice(0, -window_size),
               slice(-window_size, -shift_size),
               slice(-shift_size, None))
    w_slice = (slice(0, -window_size),
               slice(-window_size, -shift_size),
               slice(-shift_size, None))

    cnt = 0
    for h in h_slice:
        for w in w_slice:
            img_mask[h, w] = cnt
            cnt += 1

    attn_mask = img_mask.reshape(H // window_size, window_size,
                                 W // window_size, window_size).transpose(1, 2)
    attn_mask = attn_mask.reshape(-1, window_size * window_size)
    attn_mask = attn_mask.unsqueeze(1) - attn_mask.unsqueeze(2)
    attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
    return attn_mask


class PatchPartition(nn.Module):
    """Split input image into non-overlapping patches and linearly project them.

    Args:
        patch_size (int): Size of each patch (e.g., 4 for 4x4 patches).
        in_channel (int): Number of input image channels.
        hidden_d (int): Output dimension after projection.
    """

    def __init__(self, patch_size, in_channel, hidden_d):
        super().__init__()
        self.patcher = nn.Conv2d(in_channels=in_channel, out_channels=hidden_d,
                                 stride=patch_size, kernel_size=patch_size)
        self.flatter = nn.Flatten(start_dim=-2, end_dim=-1)
        self.norm = nn.LayerNorm(hidden_d)

    def forward(self, images):
        """
        Args:
            images (torch.Tensor): Input images of shape (B, C, H, W).

        Returns:
            torch.Tensor: Patch embeddings of shape (B, L, D).
        """
        patches = self.patcher(images)
        patches = self.flatter(patches).transpose(-1, -2)
        return self.norm(patches)


class WindowedAttention(nn.Module):
    """Window-based multi-head self-attention with optional shifted window support.

    Args:
        image_size (tuple): Height and width of the feature map (H, W).
        hidden_d (int): Hidden dimension.
        n_heads (int): Number of attention heads.
        window_size (int): Size of each window.
        shift_size (int): Shift size for shifted window attention.
    """

    def __init__(self, image_size, hidden_d, n_heads, window_size, shift_size):
        super().__init__()
        self.image_size = image_size
        self.n_heads = n_heads
        self.d_head = hidden_d // n_heads
        self.window_size = window_size
        self.shift_size = shift_size

        self.q_mapping = nn.Linear(hidden_d, hidden_d)
        self.k_mapping = nn.Linear(hidden_d, hidden_d)
        self.v_mapping = nn.Linear(hidden_d, hidden_d)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (B, L, D).
            mask (torch.Tensor, optional): Attention mask for shifted windows.

        Returns:
            torch.Tensor: Output tensor of shape (B, L, D).
        """
        b, l, d = x.shape
        H, W = self.image_size
        M = self.window_size
        h = self.n_heads
        dh = self.d_head
        nW = (H // M) * (W // M)

        x = x.reshape(b, H // M, M, W // M, M, d).transpose(2, 3)
        x = x.reshape(-1, M * M, d)
        b_, l_, _ = x.shape

        q = self.q_mapping(x)
        k = self.k_mapping(x)
        v = self.v_mapping(x)

        q = q.reshape(b_, l_, h, dh).transpose(1, 2)
        k = k.reshape(b_, l_, h, dh).transpose(1, 2)
        v = v.reshape(b_, l_, h, dh).transpose(1, 2)

        score = q @ k.transpose(-1, -2) / (dh ** 0.5)

        if mask is not None:
            score = score.reshape(b, nW, h, l_, l_)
            score = score + mask.unsqueeze(0).unsqueeze(2)
            score = score.reshape(b_, h, l_, l_)

        attn = self.softmax(score)
        out = attn @ v
        out = out.transpose(1, 2).reshape(b_, l_, -1)

        out = out.reshape(b, H // M, W // M, M, M, d).transpose(2, 3)
        return out.reshape(b, H * W, d)


class PatchMerging(nn.Module):
    """Downsample feature map by merging adjacent 2x2 patches and doubling channels.

    Args:
        image_size (tuple): Current feature map size (H, W) before merging.
        hidden_d (int): Input hidden dimension.
    """

    def __init__(self, image_size, hidden_d):
        super().__init__()
        self.image_size = image_size
        self.unfold = nn.Unfold(kernel_size=(2, 2), stride=2)
        self.norm = nn.LayerNorm(hidden_d * 4)
        self.proj = nn.Linear(in_features=hidden_d * 4, out_features=hidden_d * 2)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (B, L, D).

        Returns:
            torch.Tensor: Downsampled tensor of shape (B, L/4, D*2).
        """
        h, w = self.image_size
        b, l, d = x.shape
        x = x.reshape(b, h, w, d).permute(0, 3, 1, 2)
        x = self.unfold(x).reshape(b, d * 4, -1).transpose(-1, -2)
        x = self.norm(x)
        x = self.proj(x)
        return x


class SwinTransformerLayer(nn.Module):
    """A single Swin Transformer layer containing W-MSA + MLP and SW-MSA + MLP.

    Args:
        image_size (tuple): Feature map size (H, W).
        hidden_d (int): Hidden dimension.
        n_heads (int): Number of attention heads.
        window_size (int): Window size for attention.
        shift_size (int): Shift size for shifted window.
        mlp_ratio (int): Expansion ratio for MLP hidden layer.
        mlp_dropout (float): Dropout rate applied in MLP.
    """

    def __init__(self, image_size, hidden_d, n_heads, window_size, shift_size, mlp_ratio, mlp_dropout):
        super().__init__()
        self.window_size = window_size
        self.shift_size = shift_size
        self.H, self.W = image_size

        if (self.H <= self.window_size) or (self.W <= self.window_size):
            self.shift_size = 0

        self.norm1 = nn.LayerNorm(hidden_d)
        self.norm2 = nn.LayerNorm(hidden_d)
        self.norm3 = nn.LayerNorm(hidden_d)
        self.norm4 = nn.LayerNorm(hidden_d)

        self.w_msa = WindowedAttention(image_size, hidden_d, n_heads, window_size, shift_size)

        self.mlp1 = nn.Sequential(
            nn.Linear(in_features=hidden_d, out_features=hidden_d * mlp_ratio),
            nn.GELU(),
            nn.Dropout(p=mlp_dropout),
            nn.Linear(in_features=hidden_d * mlp_ratio, out_features=hidden_d),
            nn.Dropout(p=mlp_dropout),
        )
        self.mlp2 = nn.Sequential(
            nn.Linear(in_features=hidden_d, out_features=hidden_d * mlp_ratio),
            nn.GELU(),
            nn.Dropout(p=mlp_dropout),
            nn.Linear(in_features=hidden_d * mlp_ratio, out_features=hidden_d),
            nn.Dropout(p=mlp_dropout),
        )

        if self.shift_size > 0:
            mask = compute_attn_mask(image_size, window_size, shift_size)
            self.register_buffer('attn_mask', mask)
        else:
            self.attn_mask = None

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (B, L, D).

        Returns:
            torch.Tensor: Output tensor of shape (B, L, D).
        """
        b, l, d = x.shape
        H, W = self.H, self.W

        residual = x
        x = self.norm1(x)
        x = self.w_msa(x, mask=None)
        x = residual + x

        residual = x
        x = self.norm2(x)
        x = self.mlp1(x)
        x = residual + x

        residual = x
        x = self.norm3(x)
        x = x.reshape(b, H, W, d)

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            shifted_x = shifted_x.reshape(b, l, d)
            x = self.w_msa(shifted_x, mask=self.attn_mask)
            x = x.reshape(b, H, W, d)
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
            x = x.reshape(b, l, d)
        else:
            x = x.reshape(b, l, d)
            x = self.w_msa(x, mask=None)

        x = residual + x

        residual = x
        x = self.norm4(x)
        x = self.mlp2(x)
        x = residual + x

        return x


class SwinTransformerBlock(nn.Module):
    """Stack of multiple SwinTransformerLayer modules.

    Args:
        n_layers (int): Total number of attention layers (must be even).
        image_size (tuple): Feature map size (H, W).
        window_size (int): Window size for attention.
        shift_size (int): Shift size for shifted window.
        n_heads (int): Number of attention heads.
        hidden_d (int): Hidden dimension.
        mlp_dropout (float): Dropout rate in MLP layers.
        mlp_ratio (int): Expansion ratio for MLP hidden layer.
    """

    def __init__(self, n_layers, image_size, window_size, shift_size,
                 n_heads, hidden_d, mlp_dropout, mlp_ratio):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_layers // 2):
            layer = SwinTransformerLayer(image_size, hidden_d, n_heads,
                                         window_size, shift_size,
                                         mlp_ratio, mlp_dropout)
            self.layers.append(layer)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (B, L, D).

        Returns:
            torch.Tensor: Output tensor of shape (B, L, D).
        """
        for layer in self.layers:
            x = layer(x)
        return x


class SwinTransformer(nn.Module):
    """Swin Transformer model with hierarchical feature maps.

    Args:
        image_size (tuple): Input image size (H, W). Default: (224, 224).
        in_channels (int): Number of input channels. Default: 3.
        hidden_d (list): Hidden dimensions for each of the 4 stages. Default: [96, 192, 384, 768].
        patch_size (int): Patch size for initial patch partition. Default: 4.
        depth (int): Number of stages. Default: 4.
        num_classes (int): Number of output classes. Default: 1000.
        n_layers (list): Number of attention layers per stage. Default: [2, 2, 6, 2].
        window_size (int): Window size for attention. Default: 7.
        n_heads (list): Number of attention heads per stage. Default: [3, 6, 12, 24].
        mlp_ratio (int): Expansion ratio for MLP hidden layer. Default: 2.
        mlp_dropout (float): Dropout rate in MLP layers. Default: 0.1.
    """

    def __init__(self, image_size=(224, 224), in_channels=3,
                 hidden_d=None, patch_size=4, depth=4,
                 num_classes=1000, n_layers=None, window_size=7,
                 n_heads=None, mlp_ratio=2, mlp_dropout=0.1):
        super().__init__()
        if hidden_d is None:
            hidden_d = [96, 192, 384, 768]
        if n_layers is None:
            n_layers = [2, 2, 6, 2]
        if n_heads is None:
            n_heads = [3, 6, 12, 24]

        img_h, img_w = image_size
        self.layers = nn.ModuleList()

        for i in range(depth):
            stage_h = img_h // (2 ** (i + 2))
            stage_w = img_w // (2 ** (i + 2))

            if i == 0:
                patch_partition = PatchPartition(patch_size, in_channels, hidden_d[i])
                swin_block = SwinTransformerBlock(
                    image_size=(stage_h, stage_w),
                    window_size=window_size,
                    shift_size=window_size // 2,
                    n_heads=n_heads[i],
                    hidden_d=hidden_d[i],
                    mlp_dropout=mlp_dropout,
                    mlp_ratio=mlp_ratio,
                    n_layers=n_layers[i]
                )
                self.layers.append(patch_partition)
                self.layers.append(swin_block)
            else:
                prev_h = img_h // (2 ** (i + 1))
                prev_w = img_w // (2 ** (i + 1))
                patch_merging = PatchMerging(image_size=(prev_h, prev_w),
                                             hidden_d=hidden_d[i - 1])
                swin_block = SwinTransformerBlock(
                    image_size=(stage_h, stage_w),
                    window_size=window_size,
                    shift_size=window_size // 2,
                    n_heads=n_heads[i],
                    hidden_d=hidden_d[i],
                    mlp_dropout=mlp_dropout,
                    mlp_ratio=mlp_ratio,
                    n_layers=n_layers[i]
                )
                self.layers.append(patch_merging)
                self.layers.append(swin_block)

        self.norm = nn.LayerNorm(hidden_d[-1])
        self.avg_pool = nn.AdaptiveAvgPool1d(output_size=1)
        self.flatten = nn.Flatten(start_dim=-2, end_dim=-1)
        self.fc = nn.Linear(in_features=hidden_d[-1], out_features=num_classes) \
            if num_classes > 0 else nn.Identity()

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input images of shape (B, C, H, W).

        Returns:
            torch.Tensor: Classification logits of shape (B, num_classes).
        """
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x).transpose(1, 2)
        x = self.avg_pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x


def get_dataloaders(batch_size=32, num_workers=4):
    """Create ImageNet-style data loaders with standard preprocessing.

    Args:
        batch_size (int): Batch size for training and testing.
        num_workers (int): Number of subprocesses for data loading.

    Returns:
        tuple: (train_loader, test_loader) DataLoader objects.
    """
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    train_set = torchvision.datasets.CIFAR10(root='./data', train=True,
                                             download=True, transform=train_transform)
    test_set = torchvision.datasets.CIFAR10(root='./data', train=False,
                                            download=True, transform=test_transform)

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size,
                             shuffle=False, num_workers=num_workers)
    return train_loader, test_loader


def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    """Train the model for one epoch.

    Args:
        model (nn.Module): Model to train.
        loader (DataLoader): Training data loader.
        criterion: Loss function.
        optimizer: Optimizer.
        device (torch.device): Device to run on.
        epoch (int): Current epoch number.

    Returns:
        float: Average loss over the epoch.
    """
    model.train()
    running_loss = 0.0
    pbar = tqdm(loader, desc=f'Epoch {epoch}')
    for imgs, labels in pbar:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        pbar.set_postfix(loss=f'{loss.item():.3f}')
    return running_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device):
    """Evaluate model accuracy.

    Args:
        model (nn.Module): Model to evaluate.
        loader (DataLoader): Test data loader.
        device (torch.device): Device to run on.

    Returns:
        float: Top-1 accuracy (0.0 to 1.0).
    """
    model.eval()
    correct = 0
    total = 0
    for imgs, labels in tqdm(loader, desc='Evaluating'):
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        _, preds = torch.max(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total


def main():
    """Main training script for Swin Transformer."""
    batch_size = 128
    epochs = 300
    lr = 1e-3
    num_classes = 10
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader, test_loader = get_dataloaders(batch_size=batch_size)

    model = SwinTransformer(
        image_size=(224, 224),
        in_channels=3,
        patch_size=4,
        depth=4,
        num_classes=num_classes,
        hidden_d=[96, 192, 384, 768],
        n_layers=[2, 2, 6, 2],
        window_size=7,
        n_heads=[3, 6, 12, 24],
        mlp_ratio=2,
        mlp_dropout=0.1
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        test_acc = evaluate(model, test_loader, device)
        print(f'Epoch {epoch:3d} | Train Loss: {train_loss:.3f} | Test Acc: {test_acc:.3%}')

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), 'best_swin.pth')

    print(f'Training finished. Best Test Accuracy: {best_acc:.3%}')


if __name__ == '__main__':
    main()
