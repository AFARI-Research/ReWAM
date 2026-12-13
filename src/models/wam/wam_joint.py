"""WAMJoint: action attends to ALL video frames (not just historical)."""
from .wam import WAM


class WAMJoint(WAM):
    """WAM variant: action→video bidirectional attention."""

    inference_mode = "joint"

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("mask_type", "wam_joint")
        super().__init__(*args, **kwargs)

    def training_loss(self, images, actions, z_clean=None,
                      driving_command=None, ego_status=None):
        return super().training_loss(images, actions, z_clean=z_clean,
                                     mask_type="wam_joint",
                                     driving_command=driving_command,
                                     ego_status=ego_status)
