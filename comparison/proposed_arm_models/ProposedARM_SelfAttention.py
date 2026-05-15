from __future__ import annotations

from .ProposedARM import ProposedARM


class ProposedARM_SelfAttention(ProposedARM):
    def __init__(self, *args, **kwargs):
        kwargs["arm_variant"] = "self_attention"
        super().__init__(*args, **kwargs)

