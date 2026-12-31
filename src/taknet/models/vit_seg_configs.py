"""ViT settings adapted from TransUNet for the paired segmentation model."""

import ml_collections


def get_b16_config() -> ml_collections.ConfigDict:
    """Return ViT-B/16 defaults for segmentation."""
    config = ml_collections.ConfigDict()
    config.patches = ml_collections.ConfigDict({"size": (16, 16)})
    config.hidden_size = 768
    config.transformer = ml_collections.ConfigDict()
    config.transformer.mlp_dim = 3072
    config.transformer.num_heads = 12
    config.transformer.num_layers = 12
    config.transformer.attention_dropout_rate = 0.0
    config.transformer.dropout_rate = 0.1

    config.decoder_channels = (256, 128, 64, 16)
    config.n_classes = 2
    return config


def get_r50_b16_config() -> ml_collections.ConfigDict:
    """Configure the hybrid ResNetV2 and ViT-B/16 encoder."""
    config = get_b16_config()
    config.patches.grid = (16, 16)
    config.resnet = ml_collections.ConfigDict()
    config.resnet.num_layers = (3, 4, 9)
    config.resnet.width_factor = 1

    config.decoder_channels = (256, 128, 64, 16)
    config.skip_channels = [512, 256, 64, 16]
    config.n_classes = 2
    config.n_skip = 3
    return config
