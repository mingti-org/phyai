"""Immutable registration of native ObjectNav labeling and progress policies."""

from types import MappingProxyType

from .hm3d_teacher import HM3DObjectNavTeacher
from .ovon_teacher import OVONObjectNavTeacher


OBJECTNAV_TEACHERS = MappingProxyType({
    teacher.label_mode: teacher
    for teacher in (HM3DObjectNavTeacher(), OVONObjectNavTeacher())
})
