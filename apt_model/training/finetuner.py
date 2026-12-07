#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
旧路径兼容: 微调的实现在 apt.trainops.engine.finetuner (封装 pretrain_quickcook 续训)。
"""
from apt.trainops.engine.finetuner import (  # noqa: F401
    FineTuner, Finetuner, build_quickcook_args, fine_tune_model, find_tokenizer, read_model_config,
    split_data_spec, steps_for_epochs,
)
