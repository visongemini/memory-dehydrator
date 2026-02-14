#!/usr/bin/env python3
"""
Banana Long-Term Memory System - Lite Version
轻量级长期记忆系统 (无额外依赖，纯Python)

Author: Banana (OpenClaw)
Version: 1.0.0-lite
"""

import os
import json
import hashlib
import re
import math
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
import pickle

# ============================================================================
# 配置
# ============================================================================

WORKSPACE_DIR = Path.home() / ".openclaw" / "workspace"
MEMORY_DB_DIR = WORKSPACE_DIR / "memory_db"
MEMORY_DB_DIR.mkdir(parents=True, exist_ok=True)
MEMORY_FILE = MEMORY_DB_DIR / "memories.pkl"
INDEX_FILE = MEMORY_DB_DIR / "index.json"

# 简单向量化维度
VECTOR_DIM = 100

# 相似度阈值 (轻量级 embedder 效果有限，适当降低)
SIMILARITY_THRESHOLD = 0.25

# 记忆衰减：30天后的记忆权重降低
MEMORY_DECAY_DAYS = 30

# ============================================================================
# 数据模型
# ============================================================================

@dataclass
class MemoryEntry:
    """单条脱水记忆"""
    id: str
    content: str
    timestamp: str
    tags: List[str]
    source: str
    importance: int
    vector: List[float]  # 添加向量字段
    
    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "content": self.content,
            "timestamp": self.timestamp,
            "tags": self.tags,
            "source": self.source,
            "importance": self.importance,
            "vector": self.vector
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "MemoryEntry":
        return cls(**data)

# ============================================================================
# 简单 Embedding (无需外部库)
# ============================================================================

class SimpleEmbedder:
    """
    轻量级文本向量化 (基于词频和哈希)
    无需外部模型，速度够快，效果够用
    """
    
    # 停用词
    STOPWORDS = set([
        '的', '了', '是', '在', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这', '那', '什么', '怎么', '还', '可以', '让', '就是', '用', '能', '想', '它', '如果', '为', '只', '因为', '从', '被', '吗', '所以', '并', '把', '但', '时', '给', '过', '能', '而', '对', 'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'of', 'to', 'in', 'for', 'on', 'with', 'at', 'by', 'from', 'as', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'between', 'under', 'and', 'but', 'or', 'yet', 'so', 'if', 'because', 'although', 'though', 'while', 'where', 'when', 'that', 'which', 'who', 'whom', 'whose', 'what', 'this', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his', 'her', 'its', 'our', 'their'
    ])
    
    @classmethod
    def embed(cls, text: str, dim: int = VECTOR_DIM) -> List[float]:
        """
        基于字符 n-gram 的轻量级向量化
        """
        # 预处理
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # 提取词 (支持中英文)
        words = []
        # 英文单词
        words.extend(re.findall(r'[a-z]+', text))
        # 中文字符 (作为词)
        words.extend(re.findall(r'[\u4e00-\u9fff]', text))
        
        # 过滤停用词
        words = [w for w in words if w not in cls.STOPWORDS and len(w) > 1]
        
        # 如果词太少，加入字符 n-gram
        if len(words) < 5:
            chars = list(text.replace(' ', ''))
            for i in range(len(chars) - 1):
                words.append(chars[i] + chars[i+1])
        
        # 构建向量 (基于哈希)
        vector = [0.0] * dim
        for word in words:
            # 用哈希确定位置
            h = hashlib.md5(word.encode()).hexdigest()
            idx = int(h, 16) % dim
            # 词频加权
            vector[idx] += 1.0
        
        # 归一化 (L2)
        norm = math.sqrt(sum(x*x for x in vector))
        if norm > 0:
            vector = [x / norm for x in vector]
        
        return vector

# ============================================================================
# 向量存储 (纯本地实现)
# ============================================================================

class LocalMemoryStore:
    """
    本地向量存储 (pickle + 内存索引)
    """
    
    def __init__(self):
        self.memories: Dict[str, MemoryEntry] = {}
        self._load()
    
    def _load(self):
        """从磁盘加载"""
        if MEMORY_FILE.exists():
            try:
                with open(MEMORY_FILE, 'rb') as f:
                    data = pickle.load(f)
                    for entry_dict in data:
                        entry = MemoryEntry.from_dict(entry_dict)
                        self.memories[entry.id] = entry
                print(f"[Memory] 📚 加载了 {len(self.memories)} 条记忆")
            except Exception as e:
                print(f"[Memory] ⚠️ 加载失败: {e}")
    
    def _save(self):
        """保存到磁盘"""
        try:
            data = [entry.to_dict() for entry in self.memories.values()]
            with open(MEMORY_FILE, 'wb') as f:
                pickle.dump(data, f)
            
            # 同时保存 JSON 索引便于查看
            index = {
                "total": len(self.memories),
                "last_update": datetime.now().isoformat(),
                "memories": [
                    {
                        "id": e.id,
                        "timestamp": e.timestamp,
                        "tags": e.tags,
                        "content_preview": e.content[:100] + "..." if len(e.content) > 100 else e.content
                    }
                    for e in self.memories.values()
                ]
            }
            with open(INDEX_FILE, 'w', encoding='utf-8') as f:
                json.dump(index, f, ensure_ascii=False, indent=2)
                
        except Exception as e:
            print(f"[Memory] ❌ 保存失败: {e}")
    
    def add_memory(self, entry: MemoryEntry) -> bool:
        """添加一条记忆"""
        try:
            # 生成向量
            entry.vector = SimpleEmbedder.embed(entry.content)
            
            # 存储
            self.memories[entry.id] = entry
            self._save()
            
            print(f"[Memory] ✅ 记忆已存储: {entry.id[:8]}")
            return True
            
        except Exception as e:
            print(f"[Memory] ❌ 存储失败: {e}")
            return False
    
    def _cosine_similarity(self, v1: List[float], v2: List[float]) -> float:
        """计算余弦相似度"""
        dot = sum(a*b for a, b in zip(v1, v2))
        return dot  # 已经归一化，所以 dot = cos
    
    def search_memory(
        self, 
        query: str, 
        top_k: int = 5,
        tags: Optional[List[str]] = None
    ) -> List[Dict]:
        """
        检索相关记忆
        """
        if not self.memories:
            return []
        
        try:
            # 向量化查询
            query_vector = SimpleEmbedder.embed(query)
            
            # 计算相似度
            results = []
            for entry in self.memories.values():
                # 标签过滤
                if tags and not any(t in entry.tags for t in tags):
                    continue
                
                similarity = self._cosine_similarity(query_vector, entry.vector)
                
                # 时间衰减
                timestamp = datetime.fromisoformat(entry.timestamp)
                age_days = (datetime.now() - timestamp).days
                decay_factor = max(0.5, 1 - (age_days / MEMORY_DECAY_DAYS))
                
                # 重要性加权
                weighted_score = similarity * decay_factor * (entry.importance / 3)
                
                results.append({
                    'id': entry.id,
                    'content': entry.content,
                    'similarity': similarity,
                    'weighted_score': weighted_score,
                    'timestamp': entry.timestamp,
                    'tags': entry.tags,
                    'source': entry.source,
                    'importance': entry.importance,
                    'age_days': age_days
                })
            
            # 排序并过滤
            results.sort(key=lambda x: x['weighted_score'], reverse=True)
            filtered = [r for r in results[:top_k] if r['similarity'] >= SIMILARITY_THRESHOLD]
            
            return filtered
            
        except Exception as e:
            print(f"[Memory] ❌ 检索失败: {e}")
            return []
    
    def get_stats(self) -> Dict:
        """获取统计"""
        return {
            "total_memories": len(self.memories),
            "db_path": str(MEMORY_FILE),
            "embedding": "SimpleEmbedder (local, no deps)",
            "vector_dim": VECTOR_DIM
        }

# ============================================================================
# 脱水引擎 (Dehydration Engine)
# ============================================================================

class DehydrationEngine:
    """
    脱水引擎：将完整任务上下文压缩至 10% 干货
    """
    
    EXPLICIT_TRIGGERS = [
        "记住", "保存", "记下来", "别忘了", "存一下",
        "remember", "save this", "note that", "don't forget"
    ]
    
    TASK_COMPLETE_SIGNALS = [
        "搞定", "完成", "done", "finished", "解决了", "好了", "搞定", "行"
    ]
    
    @classmethod
    def should_trigger(cls, user_input: str, context: Dict) -> Tuple[bool, str]:
        """判断是否触发脱水"""
        user_lower = user_input.lower()
        
        for trigger in cls.EXPLICIT_TRIGGERS:
            if trigger in user_input or trigger in user_lower:
                return True, "explicit_save"
        
        for signal in cls.TASK_COMPLETE_SIGNALS:
            if signal in user_input or signal in user_lower:
                if context.get("has_tool_calls", False):
                    return True, "task_complete"
        
        return False, ""
    
    @classmethod
    def dehydrate(cls, full_context: str, task_type: str = "general") -> str:
        """
        脱水压缩 (简化版，直接提取关键信息)
        """
        # 先尝试简单规则脱水
        result = cls._rule_based_dehydrate(full_context)
        
        # 如果内容太短，可能是失败，用备用方案
        if len(result) < 30:
            result = cls._fallback_dehydrate(full_context)
        
        return result
    
    @classmethod
    def _rule_based_dehydrate(cls, text: str) -> str:
        """基于规则的脱水"""
        lines = text.split('\n')
        key_lines = []
        
        # 提取关键信息模式
        patterns = [
            r'(配置|设置|config|setup)[：:](.+)',
            r'(方案|solution|解决)[：:](.+)',
            r'(命令|command|cmd)[：:](.+)',
            r'(代码|code)[：:](.+)',
            r'(用户|user)要求(.+)',
            r'(偏好|prefer)(.+?)(不要|always|never)',
            r'([\w\-]+)[：:](https?://\S+)',
            r'(价格|price|价值)[：:]?\s*(\d+[\d.,]*)',
            r'(完成|搞定|已保存|已配置)(.+)',
        ]
        
        for line in lines:
            line = line.strip()
            if len(line) < 10 or len(line) > 300:
                continue
            
            for pattern in patterns:
                if re.search(pattern, line, re.IGNORECASE):
                    # 清理格式
                    line = re.sub(r'^[\s•\-\*]+', '', line)
                    if line and line not in key_lines:
                        key_lines.append(line)
                    break
        
        # 格式化输出
        if key_lines:
            return '\n'.join(f"• {line}" for line in key_lines[:5])
        
        return ""
    
    @classmethod
    def _fallback_dehydrate(cls, full_context: str) -> str:
        """备用脱水逻辑"""
        lines = full_context.split('\n')
        key_lines = []
        
        for line in lines:
            line = line.strip()
            if len(line) < 20 or len(line) > 200:
                continue
            
            # 保留包含关键词的行
            keywords = ['配置', '设置', '方案', '解决', '代码', '命令', '配置为', '修改为', '设置为', '保存到']
            if any(kw in line for kw in keywords):
                line = re.sub(r'^[\s•\-\*]+', '', line)
                if line and line not in key_lines:
                    key_lines.append(line)
        
        if key_lines:
            return '\n'.join(f"• {line}" for line in key_lines[:5])
        
        # 实在没有，取前几个非空行
        non_empty = [l.strip() for l in lines if l.strip() and len(l.strip()) > 20]
        if non_empty:
            return '\n'.join(f"• {line[:100]}" for line in non_empty[:3])
        
        return "• 任务已完成，关键信息已记录"

# ============================================================================
# 记忆管理器主类
# ============================================================================

class MemoryManager:
    """
    长期记忆系统主控制器
    """
    
    def __init__(self):
        self.store = LocalMemoryStore()
        self.dehydrator = DehydrationEngine()
    
    def process_task_completion(
        self, 
        task_context: str,
        user_input: str,
        task_type: str = "general",
        tags: Optional[List[str]] = None
    ) -> Optional[str]:
        """处理任务完成：脱水 → 存储"""
        
        should_trigger, reason = self.dehydrator.should_trigger(
            user_input, 
            {"has_tool_calls": len(task_context) > 500}
        )
        
        if not should_trigger:
            return None
        
        dehydrated = self.dehydrator.dehydrate(task_context, task_type)
        
        if not dehydrated or len(dehydrated) < 20:
            return None
        
        auto_tags = tags or self._auto_tag(dehydrated, task_type)
        importance = 5 if reason == "explicit_save" else 3
        
        # 生成 ID
        entry_id = hashlib.md5(
            f"{datetime.now().isoformat()}{dehydrated[:50]}".encode()
        ).hexdigest()[:16]
        
        entry = MemoryEntry(
            id=entry_id,
            content=dehydrated,
            timestamp=datetime.now().isoformat(),
            tags=auto_tags,
            source=reason,
            importance=importance,
            vector=[]  # 会在 add_memory 中生成
        )
        
        success = self.store.add_memory(entry)
        
        if success:
            print(f"[Memory] 🧠 长期记忆已保存 ({reason})")
            return dehydrated
        return None
    
    def _auto_tag(self, content: str, task_type: str) -> List[str]:
        """自动识别标签"""
        tags = [task_type]
        content_lower = content.lower()
        
        keywords = {
            'code': ['code', 'python', 'script', 'function', 'class', 'import', 'def ', '代码'],
            'config': ['config', '配置', 'setting', 'setup', 'yaml', 'json'],
            'preference': ['prefer', '偏好', '喜欢', '不要', 'always', 'never', '要求'],
            'fact': ['price', '价格', 'value', 'date', 'time', '数据'],
            'solution': ['solution', '解决', 'fix', '方案', '搞定', '完成']
        }
        
        for tag, kws in keywords.items():
            if any(kw in content_lower for kw in kws):
                tags.append(tag)
        
        return list(set(tags))
    
    def inject_memory(self, user_input: str, max_memories: int = 3) -> str:
        """检索记忆并格式化为注入文本"""
        memories = self.store.search_memory(user_input, top_k=max_memories)
        
        if not memories:
            return ""
        
        memory_blocks = []
        for i, mem in enumerate(memories, 1):
            age_str = f"({mem['age_days']}天前)" if mem['age_days'] > 0 else "(今天)"
            memory_blocks.append(
                f"[记忆{i}] {age_str} [{', '.join(mem['tags'])}]\n{mem['content']}"
            )
        
        context = "\n\n".join(memory_blocks)
        
        return f"""📚 **相关历史记忆**:
{context}

---
"""
    
    def explicit_save(self, content: str, tags: Optional[List[str]] = None) -> bool:
        """用户主动保存记忆"""
        entry_id = hashlib.md5(
            f"{datetime.now().isoformat()}{content[:50]}".encode()
        ).hexdigest()[:16]
        
        entry = MemoryEntry(
            id=entry_id,
            content=content,
            timestamp=datetime.now().isoformat(),
            tags=tags or ['explicit'],
            source="explicit_save",
            importance=5,
            vector=[]
        )
        return self.store.add_memory(entry)
    
    def stats(self) -> Dict:
        """获取统计"""
        return self.store.get_stats()

# ============================================================================
# CLI 接口
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Banana 长期记忆系统 (Lite)")
    parser.add_argument("action", choices=[
        "dehydrate", "search", "save", "stats", "inject"
    ])
    parser.add_argument("--content", "-c", help="要处理的内容")
    parser.add_argument("--query", "-q", help="搜索查询")
    parser.add_argument("--tags", "-t", help="标签，逗号分隔")
    parser.add_argument("--task-type", default="general", help="任务类型")
    
    args = parser.parse_args()
    
    manager = MemoryManager()
    
    if args.action == "stats":
        print(json.dumps(manager.stats(), indent=2))
    
    elif args.action == "dehydrate":
        if not args.content:
            print("错误: --content 是必需的")
            return
        result = manager.process_task_completion(
            args.content, 
            "保存",
            args.task_type,
            args.tags.split(",") if args.tags else None
        )
        if result:
            print("脱水结果:")
            print(result)
        else:
            print("未触发脱水")
    
    elif args.action == "search":
        if not args.query:
            print("错误: --query 是必需的")
            return
        results = manager.store.search_memory(
            args.query,
            tags=args.tags.split(",") if args.tags else None
        )
        print(f"找到 {len(results)} 条记忆:")
        for r in results:
            print(f"\n[相似度: {r['similarity']:.2f}] {r['timestamp']}")
            print(f"  标签: {r['tags']}")
            print(f"  内容: {r['content'][:100]}...")
    
    elif args.action == "save":
        if not args.content:
            print("错误: --content 是必需的")
            return
        success = manager.explicit_save(
            args.content,
            args.tags.split(",") if args.tags else None
        )
        print("✅ 保存成功" if success else "❌ 保存失败")
    
    elif args.action == "inject":
        if not args.query:
            print("错误: --query 是必需的")
            return
        context = manager.inject_memory(args.query)
        print(context if context else "(无相关记忆)")

if __name__ == "__main__":
    main()
