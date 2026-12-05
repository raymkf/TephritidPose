from importlib import import_module


def _optional_import(module_name, names):
    try:
        module = import_module(module_name, package=__name__)
    except ImportError:
        return
    globals().update({name: getattr(module, name) for name in names})


_optional_import(".rendered_hand_pose", ["RenderedHandPose"])
_optional_import(".hand_3d_studio", ["Hand3DStudio", "Hand3DStudioAll"])
_optional_import(".rendered_hand_pose_mt", ["RenderedHandPose_mt"])
_optional_import(".hand_3d_studio_mt", ["Hand3DStudio_mt", "Hand3DStudioAll_mt"])
_optional_import(".freihand", ["FreiHand"])
_optional_import(".real_animal_all", ["real_animal_all"])
_optional_import(".real_animal_all_mt", ["real_animal_all_mt"])
_optional_import(".animal_pose", ["animal_pose"])
_optional_import(".animal_pose_mt", ["animal_pose_mt"])
_optional_import(".synthetic_animal_sp_all", ["synthetic_animal_sp_all"])
_optional_import(".synthetic_animal_sp_all_other", ["synthetic_animal_sp_all_other"])
_optional_import(".surreal", ["SURREAL"])
_optional_import(".lsp", ["LSP"])
_optional_import(".lsp_mt", ["LSP_mt"])
_optional_import(".human36m", ["Human36M"])
_optional_import(".human36m_mt", ["Human36M_mt"])

from .fly_ultra_source import fly_ultra_source
from .fly_ultra_target import fly_ultra_target
from .fly_ultra_target_mt import fly_ultra_target_mt
