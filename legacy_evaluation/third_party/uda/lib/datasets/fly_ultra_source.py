from .fly_ultra_common import FlyUltralyticsSourceValDataset


def fly_ultra_source(**kwargs):
    return FlyUltralyticsSourceValDataset(**kwargs)


fly_ultra_source.njoints = 13
