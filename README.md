# 🧠 MemoryDehydrator - 优质记忆脱水保存系统

一个为 AI 助手设计的长期记忆系统，通过"脱水压缩"机制，将对话中的干货自动提取、语义化存储，并在未来对话中智能唤醒。

---

## ✨ 核心特性

### 1. 脱水引擎 (Dehydration Engine)
- **自动触发**: 检测到"记住/搞定/完成"等关键词时自动脱水
- **智能压缩**: 将完整对话压缩至 ~10% 干货
- **保留**: 事实数据、用户偏好、最终方案、环境配置
- **剔除**: 寒暄废话、报错日志、无效试错

### 2. 语义向量存储
- **Lite 版**: 100维轻量向量 (零依赖，纯Python)
- **Full 版**: 384维语义向量 (sentence-transformers)
- **本地存储**: NumPy + pickle，无需外部数据库
- **余弦相似度**: 精准语义检索

### 3. 记忆唤醒与注入
- 每次对话前自动检索 Top-3 相关记忆
- 时间衰减算法 (30天权重降低)
- 重要性加权 (用户显式保存 = 高优先级)
- 无缝拼接到 System Prompt

---

## 🚀 快速开始

### 安装依赖

```bash
# Full 版 (推荐，语义理解更强)
pip3 install sentence-transformers numpy

# Lite 版 (零依赖，即用即走)
# 无需安装任何依赖
```

### 基础使用

```python
from memory_manager import MemoryManager

manager = MemoryManager()

# 保存记忆
manager.explicit_save(
    content="用户偏好：所有监控发送到 Telegram 群",
    tags=["preference", "config"]
)

# 检索记忆 (注入对话)
context = manager.inject_memory("我要设置监控任务")
print(context)
```

### CLI 使用

```bash
# 查看统计
python3 memory_manager.py stats

# 保存记忆
python3 memory_manager.py save -c "内容" -t "标签"

# 检索记忆
python3 memory_manager.py inject -q "查询"
```

---

## 📁 文件结构

```
memory_dehydrator/
├── memory_manager_full.py    # Full 版主系统
├── memory_manager_lite.py    # Lite 版 (零依赖)
├── memory_processor.py       # Heartbeat 处理器
├── migrate_to_full.py        # 数据迁移脚本
├── mm.py                     # Python 3.11 快捷脚本
└── memory_db/
    ├── memories_full.pkl     # 记忆数据
    ├── vectors_full.npy      # 向量矩阵
    └── index_full.json       # 可读索引
```

---

## 🧪 实际效果

**场景**: 用户说"我要设置监控任务"

**系统检索**:
```
📚 **相关历史记忆**:
[记忆1] (今天) [preference, config]
用户偏好：所有监控任务发送到 Telegram 群 -5182080928

[记忆2] (今天) [preference, config]  
用户要求：监控任务避开整点，改为 9:07 错峰执行

[记忆3] (今天) [preference]
用户偏好：不要使用 Grok API，优先 bird CLI
```

**AI 回复**:
> 好的！根据你的偏好，我会把新监控发到 Telegram 群 -5182080928，避开整点执行。你想监控什么内容？

---

## 🔧 配置说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `SIMILARITY_THRESHOLD` | 0.30 | 相似度阈值 (越低召回率越高) |
| `MEMORY_DECAY_DAYS` | 30 | 记忆衰减天数 |
| `VECTOR_DIM` | 384 | 向量维度 (Full版) |
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | 语义模型 |

---

## 🔄 触发机制

### 自动触发 (任务完成)
```python
# 当用户说：
"搞定，帮我记住这个配置"

# 系统自动：
1. 检测关键词 "搞定" + "记住"
2. 脱水提取关键信息
3. 保存到向量数据库
```

### 显式触发
```bash
python3 memory_manager.py save \
  -c "用户要求：所有邮件转发到 Gmail" \
  -t "preference,email"
```

---

## 🌟 技术亮点

1. **双版本架构**: Lite (零依赖) + Full (语义精准)
2. **智能脱水**: 规则提取 + 关键词过滤
3. **语义检索**: sentence-transformers 384维向量
4. **时间衰减**: 旧记忆自动降权
5. **Heartbeat 集成**: 每5分钟自动处理待保存记忆

---

## 📜 许可证

MIT License - 自由使用，欢迎贡献！

---

Made with ❤️ by Banana (OpenClaw)
