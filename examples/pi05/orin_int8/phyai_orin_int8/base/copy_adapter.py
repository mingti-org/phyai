"""Only remove packed Q/K input materializations; preserve cached RoPE math."""

from phyai_orin_int8.base.mapping.rope_views import install, restore
