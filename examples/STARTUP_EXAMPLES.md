# APT Model 启动示例 - WebUI和API

本文档展示启动WebUI和API时的控制台输出示例。

---

## 🌐 WebUI启动示例

### 基础启动
```bash
python -m apt.apps.webui.app --checkpoint-dir ./checkpoints
```

### 启动输出：
```
================================================================================
🚀 APT Model WebUI 启动中...
================================================================================

📋 配置信息:
  🌐 主机地址: 0.0.0.0
  🔌 端口: 7860
  📁 Checkpoint目录: ./checkpoints
  🌍 公共分享: ❌ 否
  🔐 访问控制: ⚠️  未启用 (建议生产环境启用)

🌐 访问地址:
  📍 本地访问: http://localhost:7860
  📍 局域网访问: http://<你的IP>:7860

💡 功能说明:
  📊 训练监控 - 实时查看训练loss和学习率曲线
  🔍 梯度监控 - 监控梯度流和异常检测
  💾 Checkpoint管理 - 管理和加载模型检查点
  ✨ 推理测试 - 交互式文本生成

================================================================================
✅ WebUI 已启动！请在浏览器中打开上述地址
================================================================================

Running on local URL:  http://127.0.0.1:7860

To create a public link, set `share=True` in `launch()`.
```

---

### 带认证的启动
```bash
python -m apt.apps.webui.app \
  --checkpoint-dir ./checkpoints \
  --username admin \
  --password your_password \
  --port 7860
```

### 启动输出（带认证）：
```
================================================================================
🚀 APT Model WebUI 启动中...
================================================================================

📋 配置信息:
  🌐 主机地址: 0.0.0.0
  🔌 端口: 7860
  📁 Checkpoint目录: ./checkpoints
  🌍 公共分享: ❌ 否
  🔐 访问控制: ✅ 已启用 (用户名: admin)

🌐 访问地址:
  📍 本地访问: http://localhost:7860
  📍 局域网访问: http://<你的IP>:7860

🔑 登录凭据:
  👤 用户名: admin
  🔒 密码: your_password

💡 功能说明:
  📊 训练监控 - 实时查看训练loss和学习率曲线
  🔍 梯度监控 - 监控梯度流和异常检测
  💾 Checkpoint管理 - 管理和加载模型检查点
  ✨ 推理测试 - 交互式文本生成

================================================================================
✅ WebUI 已启动！请在浏览器中打开上述地址
================================================================================
```

---

### 公共分享模式
```bash
python -m apt.apps.webui.app \
  --checkpoint-dir ./checkpoints \
  --share
```

### 启动输出（公共分享）：
```
================================================================================
🚀 APT Model WebUI 启动中...
================================================================================

📋 配置信息:
  🌐 主机地址: 0.0.0.0
  🔌 端口: 7860
  📁 Checkpoint目录: ./checkpoints
  🌍 公共分享: ✅ 是
  🔐 访问控制: ⚠️  未启用 (建议生产环境启用)

🌐 访问地址:
  📍 本地访问: http://localhost:7860
  📍 局域网访问: http://<你的IP>:7860

💡 功能说明:
  📊 训练监控 - 实时查看训练loss和学习率曲线
  🔍 梯度监控 - 监控梯度流和异常检测
  💾 Checkpoint管理 - 管理和加载模型检查点
  ✨ 推理测试 - 交互式文本生成

================================================================================
✅ WebUI 已启动！请在浏览器中打开上述地址
================================================================================

Running on local URL:  http://127.0.0.1:7860
Running on public URL: https://xxxxx.gradio.live

This share link expires in 72 hours.
```

---

## 🚀 API服务器启动示例

### 基础启动
```bash
python -m apt.apps.api.server --checkpoint-dir ./checkpoints
```

### 启动输出：
```
================================================================================
🚀 APT Model REST API 启动中...
================================================================================

📋 配置信息:
  🌐 主机地址: 0.0.0.0
  🔌 端口: 8000
  📁 Checkpoint目录: ./checkpoints
  🔄 热重载: ❌ 未启用
  🔐 PyTorch: ✅ 可用
  🚀 FastAPI: ✅ 可用

🌐 API访问地址:
  📍 本地访问: http://localhost:8000
  📍 局域网访问: http://<你的IP>:8000

📚 API文档:
  📖 Swagger UI: http://localhost:8000/docs
  📖 ReDoc: http://localhost:8000/redoc

🔑 API访问密钥 (自动生成):
  🔐 API Key: a7f3d9e2b8c1f4e6d5a9b3c7e2f8d1a4c9e5b7d3f1a8c4e6b2d9f5a1c7e3b8d4
  💡 请妥善保存此密钥，重启后将重新生成

💡 主要端点:
  🤖 推理服务:
     POST /api/generate - 单文本生成
     POST /api/batch_generate - 批量生成
  📊 训练监控:
     GET /api/training/status - 训练状态
     GET /api/training/gradients - 梯度数据
  💾 Checkpoint管理:
     GET /api/checkpoints - 列出checkpoints
     POST /api/checkpoints/load - 加载checkpoint

📝 使用示例:
  curl -X POST http://localhost:8000/api/generate \
    -H "Content-Type: application/json" \
    -d '{"text": "你好", "max_length": 50}'

================================================================================
✅ API服务器已启动！
================================================================================

INFO:     Started server process [12345]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

---

### 带自定义API Key的启动
```bash
python -m apt.apps.api.server \
  --checkpoint-dir ./checkpoints \
  --api-key "my-secret-api-key-12345" \
  --port 8000
```

### 启动输出（自定义Key）：
```
================================================================================
🚀 APT Model REST API 启动中...
================================================================================

📋 配置信息:
  🌐 主机地址: 0.0.0.0
  🔌 端口: 8000
  📁 Checkpoint目录: ./checkpoints
  🔄 热重载: ❌ 未启用
  🔐 PyTorch: ✅ 可用
  🚀 FastAPI: ✅ 可用

🌐 API访问地址:
  📍 本地访问: http://localhost:8000
  📍 局域网访问: http://<你的IP>:8000

📚 API文档:
  📖 Swagger UI: http://localhost:8000/docs
  📖 ReDoc: http://localhost:8000/redoc

🔑 API访问密钥:
  🔐 API Key: my-secret-api-k... (已加载)

💡 主要端点:
  🤖 推理服务:
     POST /api/generate - 单文本生成
     POST /api/batch_generate - 批量生成
  📊 训练监控:
     GET /api/training/status - 训练状态
     GET /api/training/gradients - 梯度数据
  💾 Checkpoint管理:
     GET /api/checkpoints - 列出checkpoints
     POST /api/checkpoints/load - 加载checkpoint

📝 使用示例:
  curl -X POST http://localhost:8000/api/generate \
    -H "Content-Type: application/json" \
    -d '{"text": "你好", "max_length": 50}'

================================================================================
✅ API服务器已启动！
================================================================================
```

---

### 开发模式（热重载）
```bash
python -m apt.apps.api.server \
  --checkpoint-dir ./checkpoints \
  --reload \
  --port 8000
```

### 启动输出（热重载模式）：
```
================================================================================
🚀 APT Model REST API 启动中...
================================================================================

📋 配置信息:
  🌐 主机地址: 0.0.0.0
  🔌 端口: 8000
  📁 Checkpoint目录: ./checkpoints
  🔄 热重载: ✅ 已启用
  🔐 PyTorch: ✅ 可用
  🚀 FastAPI: ✅ 可用

🌐 API访问地址:
  📍 本地访问: http://localhost:8000
  📍 局域网访问: http://<你的IP>:8000

📚 API文档:
  📖 Swagger UI: http://localhost:8000/docs
  📖 ReDoc: http://localhost:8000/redoc

🔑 API访问密钥 (自动生成):
  🔐 API Key: b3e7a2f9c4d8e1a6f5b9c3e7d2a8f1c4e9b5d7a3f1c8e4b6d2f9a5c1e7b3d8
  💡 请妥善保存此密钥，重启后将重新生成

💡 主要端点:
  🤖 推理服务:
     POST /api/generate - 单文本生成
     POST /api/batch_generate - 批量生成
  📊 训练监控:
     GET /api/training/status - 训练状态
     GET /api/training/gradients - 梯度数据
  💾 Checkpoint管理:
     GET /api/checkpoints - 列出checkpoints
     POST /api/checkpoints/load - 加载checkpoint

📝 使用示例:
  curl -X POST http://localhost:8000/api/generate \
    -H "Content-Type: application/json" \
    -d '{"text": "你好", "max_length": 50}'

================================================================================
✅ API服务器已启动！
================================================================================

INFO:     Will watch for changes in these directories: ['/path/to/APT-Transformer']
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     Started reloader process [12345] using StatReload
INFO:     Started server process [12346]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
```

---

## 📌 重要说明

### WebUI访问控制
- **无认证模式**: 任何人都可以访问（仅本地开发使用）
- **认证模式**: 需要用户名和密码登录（推荐生产环境）
  ```bash
  --username admin --password your_secure_password
  ```

### API密钥管理
- **自动生成**: 启动时自动生成64字符的随机密钥
- **自定义密钥**: 使用 `--api-key` 参数指定
- **保存密钥**: 请妥善保存密钥，重启后自动生成的密钥会改变

### 端口说明
- **WebUI默认端口**: 7860
- **API默认端口**: 8000
- 可通过 `--port` 参数自定义

### 访问方式

**本地访问**:
- WebUI: http://localhost:7860
- API文档: http://localhost:8000/docs

**局域网访问**:
- 需要知道服务器的IP地址
- 确保防火墙允许对应端口

**公网访问** (仅WebUI):
- 使用 `--share` 参数
- Gradio会生成一个临时的公网链接（72小时有效）

---

## 🔧 完整命令参考

### WebUI
```bash
python -m apt.apps.webui.app \
  --checkpoint-dir <路径> \
  --port <端口> \
  --host <主机地址> \
  --username <用户名> \
  --password <密码> \
  --share
```

### API Server
```bash
python -m apt.apps.api.server \
  --checkpoint-dir <路径> \
  --port <端口> \
  --host <主机地址> \
  --api-key <密钥> \
  --reload
```

---

**提示**: 启动信息中的表情符号和格式化输出可以帮助您快速了解服务配置和访问方式！
