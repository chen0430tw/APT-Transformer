#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Command-line argument parser for APT Model tool.
Handles all command-line options and arguments for the various functionalities.

重构后的解析器：
- 支持动态命令（从命令注册中心获取）
- 插件可以添加自定义命令
"""

import argparse
import os


def get_available_commands():
    """
    获取所有可用命令（从命令注册中心）

    返回:
        list: 可用命令列表
    """
    try:
        from apt.apps.cli.command_registry import command_registry
        return command_registry.list_commands(include_placeholders=True)
    except ImportError:
        # 如果命令注册系统还未导入，返回基本命令列表
        return ['train', 'chat', 'evaluate', 'help']


def parse_arguments():
    """
    Parse command-line arguments for APT Model tool.

    Returns:
        argparse.Namespace: Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description='APT Model (自生成变换器) - Training and Evaluation Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m apt train                    - Train model with default parameters
  python -m apt train --epochs 10        - Train for 10 epochs
  python -m apt train --force-cpu        - Force CPU training
  python -m apt train --language zh      - Train with Chinese language
  python -m apt train --tokenizer-type chinese-char  - Use Chinese character tokenizer
  python -m apt test                     - Test model
  python -m apt chat                     - Interactive chat with model
  python -m apt chat --temperature 0.9   - Chat with higher temperature
  python -m apt train --language en_US   - Use English interface
  python -m apt evaluate                 - Evaluate model performance
""",
        add_help=True
    )

    # Add version argument using argparse's built-in support
    parser.add_argument('--version', action='version', version='APT Model 1.0.0')

    # Language related arguments
    parser.add_argument('--language', type=str, default="zh_CN",
                        choices=["zh_CN", "en_US"],
                        help='Interface language (default: zh_CN)')

    parser.add_argument('--language-file', type=str, default=None,
                        help='Custom language file path')

    # Action argument - 动态从命令注册中心获取可用命令，包含debug命令
    available_commands = get_available_commands()
    if available_commands and 'debug' not in available_commands:
        available_commands.append('debug')
    if available_commands and 'config' not in available_commands:
        available_commands.append('config')

    parser.add_argument('action', nargs='?', default=None,
                        choices=available_commands if available_commands else None,
                        help='Action to perform')

    # ===============================
    #  Training related arguments
    # ===============================
    training_group = parser.add_argument_group('Training Options')
    training_group.add_argument('--epochs', type=int, default=20, 
                               help='Number of training epochs (default: 20)')

    training_group.add_argument('--batch-size', type=int, default=8, 
                               help='Training batch size (default: 8)')

    training_group.add_argument('--learning-rate', type=float, default=3e-5, 
                               help='Learning rate (default: 3e-5)')

    training_group.add_argument('--save-path', type=str, default="apt_model", 
                               help='Model save path (default: "apt_model")')

    # 重点：将原本的 model-path 改为可接受多个路径
    training_group.add_argument('--model-path', type=str, nargs='+', default=["apt_model"],
                               help='One or more model load paths (default: ["apt_model"])')

    training_group.add_argument('--force-cpu', action='store_true', 
                               help='Force CPU computation even if GPU is available')
    
    training_group.add_argument('--checkpoint-freq', type=int, default=1,
                               help='Checkpoint saving frequency in epochs (default: 1)')
    
    # ===============================
    #  Tokenizer related arguments (新增)
    # ===============================
    tokenizer_group = parser.add_argument_group('Tokenizer Options')
    tokenizer_group.add_argument('--tokenizer-type', type=str, default=None,
                                choices=['gpt2', 'chinese-char', 'chinese-word'],
                                help='Tokenizer type to use (default: automatic detection)')
    
    tokenizer_group.add_argument('--model-language', type=str, default=None,
                                choices=['en', 'zh'],
                                help='Language for model training (default: automatic detection)')
    
    tokenizer_group.add_argument('--vocab-size', type=int, default=None,
                                help='Tokenizer vocabulary size (default: based on tokenizer type)')
    
    # ===============================
    #  Generation related arguments
    # ===============================
    generation_group = parser.add_argument_group('Generation Options')
    generation_group.add_argument('--temperature', type=float, default=0.7,
                                 help='Generation temperature parameter (default: 0.7)')
    generation_group.add_argument('--top-p', type=float, default=0.9,
                                 help='Generation top-p parameter (default: 0.9)')
    generation_group.add_argument('--max-length', type=int, default=50,
                                 help='Maximum generation length (default: 50)')
    generation_group.add_argument('--enable-vb', '--enable-virtual-blackwell',
                                 action='store_true', dest='enable_vb',
                                 help='Enable Virtual Blackwell GPU optimization for faster inference')
    
    # ===============================
    #  Data related arguments
    # ===============================
    data_group = parser.add_argument_group('Data Options')
    data_group.add_argument('--data-path', type=str, default=None,
                           help='External training data file path')
    data_group.add_argument('--max-samples', type=int, default=None,
                           help='Maximum number of samples to use from external data (default: all)')

    # ===============================
    #  Fine-tuning related arguments
    # ===============================
    finetune_group = parser.add_argument_group('Fine-tuning Options')
    finetune_group.add_argument('--val-data-path', type=str, default=None,
                               help='Validation data file path (for fine-tuning)')
    finetune_group.add_argument('--freeze-embeddings', action='store_true',
                               help='Freeze embedding layers during fine-tuning')
    finetune_group.add_argument('--freeze-encoder-layers', type=int, default=None,
                               help='Number of encoder layers to freeze (default: None)')
    finetune_group.add_argument('--freeze-decoder-layers', type=int, default=None,
                               help='Number of decoder layers to freeze (default: None)')
    finetune_group.add_argument('--early-stopping-patience', type=int, default=3,
                               help='Early stopping patience (default: 3)')
    finetune_group.add_argument('--eval-steps', type=int, default=100,
                               help='Evaluation interval in steps (default: 100)')
    finetune_group.add_argument('--max-steps', type=int, default=None,
                               help='fine-tune: total training steps (overrides --epochs, which is converted to steps '
                                    'from the token count of the data)')
    finetune_group.add_argument('--tokenizer-path', type=str, default=None,
                               help='fine-tune: tokenizer json (default: tokenizer.json / the only tokenizer*.json '
                                    'next to the checkpoint)')
    finetune_group.add_argument('--text-ratio', type=float, default=0.5,
                               help='fine-tune: fraction of plain-text chunks when --data-path mixes '
                                    '.json/.jsonl dialogues with plain text (default: 0.5)')
    finetune_group.add_argument('--save-steps', type=int, default=500,
                               help='Checkpoint save interval in steps (default: 500)')
    finetune_group.add_argument('--covariance', action='store_true',
                               help='fine-tune: keep running covariance (structure reflection / change / review) '
                                    'during fine-tuning; single GPU only. A covariance structure saved in the '
                                    'checkpoint is always restored, with or without this flag')

    # ===============================
    #  Cache related arguments
    # ===============================
    cache_group = parser.add_argument_group('Cache Options')
    cache_group.add_argument('--cache-dir', type=str, default=None,
                            help='Cache directory path (default: ~/.apt_cache)')
    cache_group.add_argument('--clean-days', type=int, default=30,
                            help='Clean cache files older than specified days (default: 30)')
    
    # ===============================
    #  Evaluation related arguments
    # ===============================
    eval_group = parser.add_argument_group('Evaluation Options')
    eval_group.add_argument('--eval-sets', type=str, nargs='+', default=None,
                           help='Evaluation set names (default: all)')
    eval_group.add_argument('--num-eval-samples', type=int, default=None,
                           help='Number of samples per evaluation set (default: all)')
    eval_group.add_argument('--output-dir', type=str, default=None,
                           help='Evaluation output directory')
    eval_group.add_argument('--visualize-attention', action='store_true',
                           help='Generate attention heatmaps')
    
    # ===============================
    #  Multimodal related arguments
    # ===============================
    multimodal_group = parser.add_argument_group('Multimodal Options')
    multimodal_group.add_argument('--enable-image', action='store_true',
                                 help='Enable image modality')
    multimodal_group.add_argument('--enable-audio', action='store_true',
                                 help='Enable audio modality')
    
    # ===============================
    #  Resource monitoring arguments
    # ===============================
    monitor_group = parser.add_argument_group('Monitoring Options')
    monitor_group.add_argument('--monitor-resources', action='store_true',
                              help='Enable resource monitoring')
    monitor_group.add_argument('--log-interval', type=int, default=10,
                              help='Resource monitoring log interval in seconds (default: 10)')
    
    # ===============================
    #  Visualization related arguments
    # ===============================
    visual_group = parser.add_argument_group('Visualization Options')
    visual_group.add_argument('--create-plots', action='store_true',
                             help='Create training/evaluation plots')
    visual_group.add_argument('--plot-format', type=str, default='png',
                             choices=['png', 'pdf', 'svg', 'jpg'],
                             help='Plot format (default: png)')
    
    # ===============================
    #  Other arguments
    # ===============================
    other_group = parser.add_argument_group('Other Options')
    other_group.add_argument('--verbose', action='store_true',
                            help='Show detailed log information')
    other_group.add_argument('--seed', type=int, default=42,
                            help='Random seed (default: 42)')

    # 用于训练时间估算的 dataset-size 参数
    parser.add_argument('--dataset-size', type=int, default=1000,
                        help='Pseudo dataset size for training time estimation (default: 1000)')

    # ===============================
    #  APX Model Packaging arguments
    # ===============================
    apx_group = parser.add_argument_group('APX Packaging Options')
    apx_group.add_argument('--src', type=str, default=None,
                          help='Source model directory for APX packaging')
    apx_group.add_argument('--out', type=str, default=None,
                          help='Output APX file path')
    apx_group.add_argument('--name', type=str, default=None,
                          help='Model name for APX package')
    apx_group.add_argument('--model-version', type=str, default='1.0.0',
                          help='Model version for APX package (default: 1.0.0)')
    apx_group.add_argument('--adapter', type=str, default='hf',
                          choices=['hf', 'stub'],
                          help='Adapter type: hf (HuggingFace) or stub (default: hf)')
    apx_group.add_argument('--mode', type=str, default='full',
                          choices=['full', 'thin'],
                          help='Packaging mode: full (copy files) or thin (placeholders) (default: full)')
    apx_group.add_argument('--weights-glob', type=str, default=None,
                          help='Weight file glob pattern (e.g., "*.safetensors")')
    apx_group.add_argument('--tokenizer-glob', type=str, default=None,
                          help='Tokenizer file glob pattern')
    apx_group.add_argument('--config-file', type=str, default=None,
                          help='Explicit config.json file path')
    apx_group.add_argument('--prefers', type=str, default='builtin',
                          choices=['builtin', 'plugin'],
                          help='Preference for builtin vs plugin (default: builtin)')
    apx_group.add_argument('--capability', type=str, action='append', default=None,
                          help='Explicit capability (can be specified multiple times)')
    apx_group.add_argument('--compose', type=str, action='append', default=None,
                          help='Compose key=value (can be specified multiple times)')
    apx_group.add_argument('--add-test', action='store_true', default=False,
                          help='Add smoke test to APX package')
    apx_group.add_argument('--no-auto-detect', action='store_true', default=False,
                          help='Disable automatic capability detection')
    apx_group.add_argument('--apx', type=str, default=None,
                          help='APX file path for info command')

    # ===============================
    #  Config command arguments
    # ===============================
    config_group = parser.add_argument_group('Config Command Options')
    config_group.add_argument('--show', dest='show_config', action='store_true',
                             help='Show all current configuration')
    config_group.add_argument('--set-debug', type=str, metavar='on|off',
                             help='Enable or disable debug mode (on/off)')
    config_group.add_argument('--get', dest='get_config', type=str, metavar='KEY',
                             help='Get specific configuration value')
    config_group.add_argument('--set-key', dest='set_config_key', type=str, metavar='KEY',
                             help='Configuration key to set (use with --set-value)')
    config_group.add_argument('--set-value', dest='set_config_value', type=str, metavar='VALUE',
                             help='Configuration value to set (use with --set-key)')
    config_group.add_argument('--reset', dest='reset_config', action='store_true',
                             help='Reset configuration to default')

    # ===============================
    #  Debug command arguments
    # ===============================
    # --type 被多个命令共用, 各命令自己校验取值
    parser.add_argument('--type', type=str, default=None,
                        help='debug: io|model|data|tokenizer|all; list: models|data|checkpoints|all; '
                             'prune: checkpoints|cache|old|all')

    # ===============================
    #  模型/文件管理命令参数 (info, size, test, list, prune, backup, compare, process-data)
    # ===============================
    manage_group = parser.add_argument_group('Model & File Management Options')
    manage_group.add_argument('--model', type=str, default=None,
                              help='Model directory or file (info, size, test, backup, upload, export-ollama)')
    manage_group.add_argument('--models', type=str, nargs='+', default=None,
                              help='Models to compare as name:path, e.g. big:./m small:./st (compare)')
    manage_group.add_argument('--data', type=str, default=None, help='Data file (info, size)')
    manage_group.add_argument('--dir', type=str, default=None,
                              help='Directory to scan (list, size, prune, backup; default: current directory)')
    manage_group.add_argument('--input', type=str, default=None, help='Input file (process-data)')
    manage_group.add_argument('--output', type=str, default=None,
                              help='Output path (process-data, backup, export-ollama)')
    manage_group.add_argument('--prompt', type=str, default=None, help='Single test prompt (test)')
    manage_group.add_argument('--prompts', type=str, nargs='+', default=None, help='Prompts to compare with (compare)')
    manage_group.add_argument('--test-file', type=str, default=None, help='File with one prompt per line (test)')
    manage_group.add_argument('--num-samples', type=int, default=10, help='Number of prompts to compare (compare)')
    manage_group.add_argument('--detailed', action='store_true', help='Show per-layer details (size)')
    manage_group.add_argument('--keep', type=int, default=3, help='Checkpoints to keep (prune, default: 3)')
    manage_group.add_argument('--days', type=int, default=30, help='Age threshold in days (prune, default: 30)')
    manage_group.add_argument('--execute', action='store_true',
                              help='prune: actually delete files (default is preview only)')
    manage_group.add_argument('--no-compress', dest='compress', action='store_false',
                              help='backup: copy instead of creating an archive')
    manage_group.add_argument('--exclude-checkpoints', action='store_true', help='backup: skip checkpoint files')
    manage_group.add_argument('--lowercase', action='store_true', help='process-data: lowercase text')
    manage_group.add_argument('--remove-accents', action='store_true', help='process-data: strip accents')
    manage_group.add_argument('--no-clean', dest='clean', action='store_false', help='process-data: skip cleaning')

    # ===============================
    #  发布命令参数 (upload, export-ollama)
    # ===============================
    publish_group = parser.add_argument_group('Upload & Export Options')
    publish_group.add_argument('--repo', type=str, default=None, help='Target repo id (upload)')
    publish_group.add_argument('--platform', type=str, default='huggingface',
                               choices=['huggingface', 'modelscope'], help='Upload platform (default: huggingface)')
    publish_group.add_argument('--private', action='store_true', help='Create a private repo (upload)')
    publish_group.add_argument('--message', type=str, default='Upload model via APT CLI', help='Commit message (upload)')
    publish_group.add_argument('--model-name', type=str, default='apt-model', help='Ollama model name (export-ollama)')
    publish_group.add_argument('--quantization', type=str, default='Q4_K_M', help='Ollama quantization (default: Q4_K_M)')
    publish_group.add_argument('--context-length', type=int, default=2048, help='Ollama context length (default: 2048)')
    publish_group.add_argument('--register', action='store_true', help='export-ollama: register with local Ollama')

    # ===============================
    #  HuggingFace / 推理 / 蒸馏训练参数
    # ===============================
    hf_group = parser.add_argument_group('HF, Reasoning & Distillation Training Options')
    hf_group.add_argument('--base-model', type=str, default='gpt2',
                          help='HuggingFace model id or local path (train-hf, train-reasoning; default: gpt2)')
    hf_group.add_argument('--test-split', type=float, default=0.1, help='train-hf validation split (default: 0.1)')
    hf_group.add_argument('--eval-batch-size', type=int, default=8, help='train-hf eval batch size')
    hf_group.add_argument('--weight-decay', type=float, default=0.01, help='train-hf weight decay')
    hf_group.add_argument('--warmup-steps', type=int, default=0, help='train-hf warmup steps')
    hf_group.add_argument('--logging-steps', type=int, default=10, help='train-hf logging interval')
    hf_group.add_argument('--save-total-limit', type=int, default=2, help='train-hf checkpoints to keep')
    hf_group.add_argument('--vein-rank', type=int, default=4, help='train-reasoning vein subspace rank')
    hf_group.add_argument('--max-reasoning-steps', type=int, default=6, help='train-reasoning max reasoning steps')
    hf_group.add_argument('--global-budget', type=float, default=0.15, help='train-reasoning global budget')
    hf_group.add_argument('--no-budget', dest='use_budgeted', action='store_false',
                          help='train-reasoning: disable budgeted reasoning')
    hf_group.add_argument('--student-model', type=str, default=None,
                          help='distill: student model directory (saved by apt train)')
    hf_group.add_argument('--teacher-model', type=str, default=None,
                          help='distill: local teacher model directory (saved by apt train)')
    hf_group.add_argument('--distill-temperature', type=float, default=4.0, help='distill: softmax temperature')
    hf_group.add_argument('--alpha', type=float, default=0.7, help='distill: weight of KD loss (default: 0.7)')
    hf_group.add_argument('--beta', type=float, default=0.3, help='distill: weight of CE loss (default: 0.3)')

    return parser.parse_args()


def get_config_from_args(args):
    """
    Create a configuration dictionary from parsed arguments.
    
    Args:
        args (argparse.Namespace): Parsed arguments
        
    Returns:
        dict: Configuration dictionary
    """
    # Convert arguments to a dictionary
    config = vars(args).copy()
    
    # Add additional configurations based on arguments
    config['device'] = 'cpu' if args.force_cpu else 'auto'
    
    # Set paths relative to the script location if needed
    if args.save_path and not os.path.isabs(args.save_path):
        config['save_path_abs'] = os.path.abspath(args.save_path)
    
    #
    # 注意，这里 model_path 是一个列表
    # 我们可以把第一个值当做默认值，也可以不做处理
    #
    if args.model_path:
        config['model_path_abs'] = [os.path.abspath(mp) for mp in args.model_path]
    
    return config

if __name__ == "__main__":
    # Test parser
    args = parse_arguments()
    config = get_config_from_args(args)
    print("Parsed arguments:")
    for key, value in vars(args).items():
        print(f"  {key}: {value}")
    
    print("\nConfiguration:")
    for key, value in config.items():
        if key not in vars(args):
            print(f"  {key}: {value}")
