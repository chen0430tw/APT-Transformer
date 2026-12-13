#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
旧路径兼容: 重导出 apt.model.architectures 的全部模型。
(原先指向不存在的 apt.apt_model, 并且有语法错误)
"""

from apt.model.architectures import *  # noqa: F401, F403
from apt.model.architectures import __all__  # noqa: F401
