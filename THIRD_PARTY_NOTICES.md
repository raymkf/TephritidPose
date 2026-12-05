# Third-party notices

TephritidPose uses portions of the following projects. Preserve their copyright, license and source-file notices when redistributing these components. Specific files carry terms in addition to the license at the root of the upstream repository.

| Implementation | Included material and source |
|---|---|
| Unified | `mean_teacher/unified/repo/` and portions of the legacy evaluator use the [Unified pose implementation](https://github.com/VisionLearningGroup/UDA_PoseEstimation/tree/baf85f17442ac08fdbd5ce230d3a988d01d35154). See its [MIT license](mean_teacher/unified/repo/LICENSE). |
| DAML | `mean_teacher/daml/repo/` adapts the [DAML pose implementation](https://github.com/sunshinglight/DAML_PoseEstimation/tree/367c350e7a781e1c4aaf56625ac8fbe7c0a0b11a). See its [MIT license](mean_teacher/daml/repo/LICENSE) and the file-specific terms below. |
| RegDA | `regda/third_party/regda/` contains a subset of the [RegDA example and Transfer Learning Library](https://github.com/thuml/Transfer-Learning-Library/tree/master/examples/domain_adaptation/keypoint_detection), with its [upstream license](regda/third_party/regda/LICENSE). |
| SciPy | `mean_teacher/downloads/scipy_legacy_pilutil.py` supplies the [SciPy 1.2.1 image functions](https://github.com/scipy/scipy/blob/v1.2.1/scipy/misc/pilutil.py). The [SciPy license](third_party_licenses/scipy.txt) accompanies this copy. |
| Mean Teacher | The header of DAML's [ramps.py](mean_teacher/daml/repo/lib/ramps.py) credits Curious AI Ltd. and specifies [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the [Mean Teacher project license](third_party_licenses/mean_teacher.txt). |
| Runtime compatibility packages | The included copies of webcolors, wcwidth and PrettyTable retain their license texts in their own `.dist-info/` directories. |

Some bundled upstream modules credit other projects. License texts accompany the original file-level attributions for [Microsoft human pose estimation](third_party_licenses/microsoft_pose.txt), [pose-hg-train](third_party_licenses/pose_hg.txt), [pytorch-loss](third_party_licenses/pytorch_loss.txt), [OpenMMLab](third_party_licenses/mmcv.txt), [MixStyle](third_party_licenses/mixstyle.txt), [IDM](third_party_licenses/idm.txt), [eSPGAN](third_party_licenses/espgan.txt), [IBN-Net](third_party_licenses/ibn_net.txt), [DomainBed](third_party_licenses/domainbed.txt), [MMT](third_party_licenses/mmt.txt), [SpCL](third_party_licenses/spcl.txt) and [CycleGAN and pix2pix](third_party_licenses/cyclegan.txt).
