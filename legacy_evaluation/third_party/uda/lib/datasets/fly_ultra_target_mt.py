from .fly_ultra_common import FlyUltralyticsTargetMTDataset


def fly_ultra_target_mt(**kwargs):
    return FlyUltralyticsTargetMTDataset(**kwargs)


fly_ultra_target_mt.njoints = 13
