from __future__ import annotations

from .ProposedARM import ProposedARM


class ProposedARM_ChannelSpatial(ProposedARM):
    def __init__(self, *args, **kwargs):
        kwargs["arm_variant"] = "channel_spatial"
        super().__init__(*args, **kwargs)

