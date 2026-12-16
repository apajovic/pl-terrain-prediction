# models/__init__.py
# This package will contain all model definitions.
import copy


def _build_transunet(config, default_variant):
    from .transunet import VisionTransformer as TransUNet
    from .transunet import CONFIGS

    model_params = config.get('model.params', {}) or {}
    variant = model_params.get('variant', default_variant)
    transunet_config = copy.deepcopy(CONFIGS[variant])

    if 'hidden_size' in model_params:
        transunet_config.hidden_size = int(model_params['hidden_size'])
    if 'num_layers' in model_params:
        transunet_config.transformer.num_layers = int(model_params['num_layers'])
    if 'num_heads' in model_params:
        transunet_config.transformer.num_heads = int(model_params['num_heads'])
    if 'mlp_dim' in model_params:
        transunet_config.transformer.mlp_dim = int(model_params['mlp_dim'])
    if 'dropout_rate' in model_params:
        transunet_config.transformer.dropout_rate = float(model_params['dropout_rate'])
    if 'attention_dropout_rate' in model_params:
        transunet_config.transformer.attention_dropout_rate = float(
            model_params['attention_dropout_rate']
        )
    if 'decoder_channels' in model_params:
        transunet_config.decoder_channels = tuple(model_params['decoder_channels'])
    if 'n_skip' in model_params:
        transunet_config.n_skip = int(model_params['n_skip'])
    if 'patch_size' in model_params and not hasattr(transunet_config.patches, 'grid'):
        patch_size = int(model_params['patch_size'])
        transunet_config.patches.size = (patch_size, patch_size)

    hidden_size = int(transunet_config.hidden_size)
    num_heads = int(transunet_config.transformer.num_heads)
    if hidden_size % num_heads != 0:
        raise ValueError(
            f"TransUNet hidden_size ({hidden_size}) must be divisible by "
            f"num_heads ({num_heads})"
        )

    return TransUNet(
        config=transunet_config,
        img_size=int(model_params.get('img_size', 256)),
    )


def get_model(config):
    model_name = config.get('model.name', 'unet').lower()
    if model_name == 'unet':
        from .unet import UNet
        return UNet(config)
    elif model_name == 'pmnet_v1':
        from .pmnet_v1 import PMNet as PMNetV1
        return PMNetV1(config)
    elif model_name == 'pmnet_v3':
        from .pmnet_v3 import PMNet as PMNetV3
        return PMNetV3(config)
    elif model_name == 'radiounet':
        from .radiounet import RadioWNet
        return RadioWNet(config)
    elif model_name == 'vgg16':
        from .vgg16 import Model as VGG16
        return VGG16(config)
    elif model_name == 'transunet':
        return _build_transunet(config, 'ViT-SMOL')
    elif model_name == 'transunet-r50':
        return _build_transunet(config, 'R50-ViT-B_16')
    elif model_name == 'transunet-b32':
        return _build_transunet(config, 'ViT-B_32')
    elif model_name == 'polar-transunet':
        from .polar_transunet import CompactPolarTransUNet
        return CompactPolarTransUNet(config)
    elif model_name == 'polar-mamba':
        from .polar_mamba import PolarAxialMambaUNet
        return PolarAxialMambaUNet(config)
    elif model_name == 'polar-hybrid':
        from .polar_hybrid import PolarHybridUNet
        return PolarHybridUNet(config)

    elif model_name == 'tiny_vit':
        from .tiny_vit import TinyViT, tiny_vit_5m_256
        import numpy as np
        net = tiny_vit_5m_256()
        # net.load_from(weights=np.load("src/python/models/pretrained/tiny_vit_5m_22kto1k_distill.pth"))
        return net
    elif model_name == 'rmtransformer':
        from .rmtransformer import RMTransformer
        model_config = config.get('model', {}).get('params', {})
        return RMTransformer(config, **model_config)
    elif model_name == 'mamba':
        from .mamba import RadioMambaNet
        model_config = config.get('model', {}).get('params', {})
        return RadioMambaNet(
            in_channels=int(model_config.get('input_channels', 3)),
            out_channels=int(model_config.get('out_channels', 1)),
            dims=list(model_config.get('dims', [32, 64, 128, 256])),
            depths=list(model_config.get('depths', [2, 2, 2, 2])),
            ssm_d_state=int(model_config.get('ssm_d_state', 16)),
            ssm_d_conv=int(model_config.get('ssm_d_conv', 4)),
            ssm_expand=int(model_config.get('ssm_expand', 2)),
        )

    # Add more models here as needed
    else:
        raise ValueError(f"Unknown model name: {model_name}")
