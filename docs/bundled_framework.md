# Bundled training framework

The ms-swift/ directory is a full source copy of the framework used by the selected training recipe. Install it with pip install -e ./ms-swift. scripts/train.sh puts this copy first on PYTHONPATH for Phase B.

The OPSD integration reads teacher_prompt from each sample, replaces the teacher user context, and keeps student/teacher responses aligned. Core implementation: ms-swift/swift/rlhf_trainers/gkd_trainer.py. Dataset preprocessing retains teacher_prompt. Media-decoding changes provide typed errors for unreadable inputs.

The bundled code, licenses and upstream documentation are preserved. The historical SODA integration patch is in docs/ms_swift_changes.patch. The bundled source is the executable framework used by this repository.

SODA's Apache2.0 license is at LICENSE; the framework's Apache2.0 license is at ms-swift/LICENSE. Upstream contribution and third-party notices remain in ms-swift/.
