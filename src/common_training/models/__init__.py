
from src.common_training.models.AE_NODE.model import AE_NODE
from src.common_training.models.FNO.model import FNO


def get_model(which_model: str, config_training: dict, config_model: dict):
    if which_model == 'AE_NODE':
        return AE_NODE(config_training, config_model)
    elif which_model == 'FNO':
        return FNO(config_training, config_model)
    else:
        raise ValueError(f'Unknown model: {which_model}')
