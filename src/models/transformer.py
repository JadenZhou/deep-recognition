"""
transformer.py
Name: Jaden Zhou
Date: April 2026
Purpose: Defines a transformer-based MNIST classifier using the provided
NetTransformer template structure.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NetConfig:
    """
    Configuration container for the transformer network.
    """

    def __init__(
        self,
        name="vit_base",
        dataset="mnist",
        patch_size=4,
        stride=2,
        embed_dim=48,
        depth=4,
        num_heads=8,
        mlp_dim=128,
        dropout=0.1,
        use_cls_token=False,
        epochs=15,
        batch_size=64,
        lr=1e-3,
        weight_decay=1e-4,
        seed=0,
        optimizer="adamw",
        device="mps",
    ):
        """
        Initializes transformer hyperparameters and fixed dataset attributes.

        Args:
            name (str): Model name.
            dataset (str): Dataset name.
            patch_size (int): Patch size for tokenization.
            stride (int): Patch stride.
            embed_dim (int): Token embedding dimension.
            depth (int): Number of transformer encoder layers.
            num_heads (int): Number of attention heads.
            mlp_dim (int): Hidden dimension for the classifier MLP.
            dropout (float): Dropout probability.
            use_cls_token (bool): Whether to prepend a CLS token.
            epochs (int): Number of training epochs.
            batch_size (int): Training batch size.
            lr (float): Learning rate.
            weight_decay (float): Weight decay strength.
            seed (int): Random seed.
            optimizer (str): Optimizer name.
            device (str): Preferred device string.
        """
        self.image_size = 28
        self.in_channels = 1
        self.num_classes = 10

        self.name = name
        self.dataset = dataset
        self.patch_size = patch_size
        self.stride = stride
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.dropout = dropout
        self.use_cls_token = use_cls_token
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed
        self.optimizer = optimizer
        self.device = device

        s = (
            "Name,Dataset,PatchSize,Stride,Dim,Depth,Heads,MLPDim,Dropout,"
            "CLS,Epochs,Batch,LR,Decay,Seed,Optimizer,TestAcc,BestEpoch\n"
        )
        s += "%s,%s,%d,%d,%d,%d,%d,%d,%0.2f,%s,%d,%d,%f,%f,%d,%s," % (
            self.name,
            self.dataset,
            self.patch_size,
            self.stride,
            self.embed_dim,
            self.depth,
            self.num_heads,
            self.mlp_dim,
            self.dropout,
            self.use_cls_token,
            self.epochs,
            self.batch_size,
            self.lr,
            self.weight_decay,
            self.seed,
            self.optimizer,
        )
        self.config_string = s


class PatchEmbedding(nn.Module):
    """
    Converts an image into a sequence of patch embeddings.

    Input:
        x of shape (B, C, H, W)

    Output:
        tokens of shape (B, N, D)

    where:
        B = batch size
        N = number of patches (tokens)
        D = embedding dimension
    """

    def __init__(
        self,
        image_size,
        patch_size,
        stride,
        in_channels,
        embed_dim,
    ):
        """
        Initializes patch extraction and projection layers.

        Args:
            image_size (int): Input image size.
            patch_size (int): Patch size.
            stride (int): Patch stride.
            in_channels (int): Number of image channels.
            embed_dim (int): Token embedding dimension.
        """
        super().__init__()

        self.image_size = image_size
        self.patch_size = patch_size
        self.stride = stride
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        self.unfold = nn.Unfold(
            kernel_size=patch_size,
            stride=stride,
        )

        self.patch_dim = in_channels * patch_size * patch_size
        self.proj = nn.Linear(self.patch_dim, self.embed_dim)
        self.num_patches = self._compute_num_patches()

    def _compute_num_patches(self):
        """
        Computes the total number of extracted patches.

        Returns:
            int: Number of patches.
        """
        positions_per_dim = ((self.image_size - self.patch_size) // self.stride) + 1
        return positions_per_dim * positions_per_dim

    def forward(self, x):
        """
        Extracts patches and projects them into embedding space.

        Args:
            x (torch.Tensor): Input image batch of shape (B, C, H, W).

        Returns:
            torch.Tensor: Patch token sequence of shape (B, N, D).
        """
        x = self.unfold(x)
        x = x.transpose(1, 2)
        x = self.proj(x)
        return x


class NetTransformer(nn.Module):
    """
    Transformer-based network for MNIST classification.
    """

    def __init__(self, config):
        """
        Initializes the transformer model from a NetConfig object.

        Args:
            config (NetConfig): Transformer configuration.
        """
        super(NetTransformer, self).__init__()

        self.patch_embed = PatchEmbedding(
            image_size=config.image_size,
            patch_size=config.patch_size,
            stride=config.stride,
            in_channels=config.in_channels,
            embed_dim=config.embed_dim,
        )

        num_tokens = self.patch_embed.num_patches
        print("Number of tokens: %d" % (num_tokens))

        self.use_cls_token = config.use_cls_token

        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
            total_tokens = num_tokens + 1
        else:
            self.cls_token = None
            total_tokens = num_tokens

        self.pos_embed = nn.Parameter(torch.zeros(1, total_tokens, config.embed_dim))
        self.pos_dropout = nn.Dropout(config.dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.embed_dim,
            nhead=config.num_heads,
            dim_feedforward=config.mlp_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=config.depth,
        )

        self.norm = nn.LayerNorm(config.embed_dim)

        self.classifier = nn.Sequential(
            nn.Linear(config.embed_dim, config.mlp_dim),
            nn.GELU(),
            nn.Linear(config.mlp_dim, config.num_classes),
        )

        self._init_parameters()

    def _init_parameters(self):
        """
        Initializes learned positional embeddings and optional CLS token.

        Returns:
            None
        """
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        """
        Executes a forward pass through the transformer network.

        Args:
            x (torch.Tensor): Input batch of shape (B, 1, 28, 28).

        Returns:
            torch.Tensor: Log-probabilities for 10 digit classes.
        """
        # Convert the image into patch tokens.
        x = self.patch_embed(x)

        batch_size = x.size(0)

        # Optionally prepend a CLS token for classification.
        if self.use_cls_token:
            cls_token = self.cls_token.expand(batch_size, -1, -1)
            x = torch.cat([cls_token, x], dim=1)

        # Add learned positional embeddings to each token.
        x = x + self.pos_embed

        # Apply dropout after patch/token embedding.
        x = self.pos_dropout(x)

        # Run the token sequence through the transformer encoder.
        x = self.encoder(x)

        # Either use the CLS token or average all token vectors.
        if self.use_cls_token:
            x = x[:, 0]
        else:
            x = x.mean(dim=1)

        # Normalize the final token representation before classification.
        x = self.norm(x)

        # Classify using the MLP head.
        x = self.classifier(x)

        # Return log-probabilities to match the rest of the project.
        return F.log_softmax(x, dim=1)
