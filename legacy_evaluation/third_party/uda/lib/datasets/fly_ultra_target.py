from .fly_ultra_common import FlyUltralyticsTargetDataset


def fly_ultra_target(**kwargs):
    return FlyUltralyticsTargetDataset(**kwargs)


fly_ultra_target.njoints = 13
