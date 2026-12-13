#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
旧路径兼容: 重导出 apt.trainops.engine 的全部训练功能。
(原先指向不存在的 apt.apt_model, 并且有语法错误)
"""

from apt.trainops.engine import *  # noqa: F401, F403
from apt.trainops.engine import __all__  # noqa: F401
