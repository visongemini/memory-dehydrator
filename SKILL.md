---
name: memory-dehydrator
description: 长期记忆系统 - 通过脱水压缩自动保存用户偏好和关键信息，并在未来对话中智能唤醒
version: 1.0.0
author: Banana (OpenClaw)
license: MIT
homepage: https://github.com/badvison/memory-dehydrator
---

# MemoryDehydrator - 优质记忆脱水保存系统

## 简介

为 AI 助手设计的长期记忆系统，通过"脱水压缩"机制：
- 自动提取对话干货（事实、偏好、配置、方案）
- 语义化向量存储
- 智能检索注入

## 安装

```bash
# Full 版 (推荐)
pip3 install sentence-transformers numpy

# Lite 版 (零依赖)
# 无需安装
```

## 使用

```python
from memory_dehydrator.memory_manager_full import MemoryManager

manager = MemoryManager()

# 保存记忆
manager.explicit_save("用户偏好：发送到 Telegram 群", ["preference"])

# 检索记忆
context = manager.inject_memory("我要设置监控")
```

## 触发关键词

系统自动检测并保存：
- "记住"、"保存"、"记下来"
- "搞定"、"完成"、"解决了" + 有工具调用

## 特性

- ✅ Lite + Full 双版本
- ✅ 384维语义向量 (all-MiniLM-L6-v2)
- ✅ 余弦相似度检索
- ✅ 时间衰减算法
- ✅ 自动标签分类
- ✅ Heartbeat 集成

## 文件

| 文件 | 说明 |
|------|------|
| `memory_manager_full.py` | Full 版主系统 |
| `memory_manager_lite.py` | Lite 版 (零依赖) |
| `memory_processor.py` | Heartbeat 处理器 |
| `migrate_to_full.py` | 数据迁移 |
| `mm.py` | Python 3.11 快捷脚本 |
