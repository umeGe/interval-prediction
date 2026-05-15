from __future__ import annotations

from .ProposedARM import ProposedARM


class ProposedARM_SE(ProposedARM):
    def __init__(self, *args, **kwargs):
        kwargs["arm_variant"] = "se"
        super().__init__(*args, **kwargs)

