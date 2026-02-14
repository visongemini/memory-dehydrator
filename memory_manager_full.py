#!/usr/bin/env python3
"""
Banana Long-Term Memory System - Full Compatible Version
完整版长期记忆系统（兼容 Python 3.14，无需 ChromaDB）

使用: sentence-transformers + FAISS-like 本地索引
Author: Banana (OpenClaw)
Version: 1.0.0-full-compatible
"""

import os
import json
import hashlib
import re
import math
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
import pickle

# 尝试导入 sentence-transformers
try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False
    print("[Memory] ⚠️ sentence-transformers 未安装，使用备用方案")

# ============================================================================
# 配置
# ============================================================================

WORKSPACE_DIR = Path.home() / ".openclaw" / "workspace"
MEMORY_DB_DIR = WORKSPACE_DIR / "memory_db"
MEMORY_DB_DIR.mkdir(parents=True, exist_ok=True)

MEMORY_FILE = MEMORY_DB_DIR / "memories_full.pkl"
INDEX_FILE = MEMORY_DB_DIR / "index_full.json"
VECTORS_FILE = MEMORY_DB_DIR / "vectors_full.npy"

# Embedding 模型
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
VECTOR_DIM = 384  # all-MiniLM-L6-v2 的维度

# 相似度阈值 (降低到 0.30 提高召回率)
SIMILARITY_THRESHOLD = 0.30

# 记忆衰减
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
    vector: Optional[np.ndarray] = None
    
    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "content": self.content,
            "timestamp": self.timestamp,
            "tags": self.tags,
            "source": self.source,
            "importance": self.importance,
            "vector": self.vector.tolist() if self.vector is not None else None
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "MemoryEntry":
        entry = cls(
            id=data["id"],
            content=data["content"],
            timestamp=data["timestamp"],
            tags=data["tags"],
            source=data["source"],
            importance=data["importance"]
        )
        if data.get("vector"):
            entry.vector = np.array(data["vector"])
        return entry

# ============================================================================
# Embedding 模型
# ============================================================================

class EmbeddingModel:
    """
    Sentence Transformer 封装
    """
    
    def __init__(self):
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """加载或下载模型"""
        if not ST_AVAILABLE:
            return
        
        model_path = WORKSPACE_DIR / "models" / EMBEDDING_MODEL
        
        try:
            if model_path.exists():
                print(f"[Memory] 📦 加载本地模型...")
                self.model = SentenceTransformer(str(model_path))
            else:
                print(f"[Memory] 🔽 首次运行，下载 {EMBEDDING_MODEL} (~80MB)...")
                self.model = SentenceTransformer(EMBEDDING_MODEL)
                # 保存到本地
                model_path.parent.mkdir(parents=True, exist_ok=True)
                self.model.save(str(model_path))
                print(f"[Memory] ✅ 模型已缓存到 {model_path}")
        except Exception as e:
            print(f"[Memory] ❌ 模型加载失败: {e}")
            self.model = None
    
    def embed(self, text: str) -> np.ndarray:
        """文本向量化"""
        if self.model:
            # 使用 sentence-transformers
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding
        else:
            # 备用：简单哈希向量化
            return self._simple_embed(text)
    
    def _simple_embed(self, text: str) -> np.ndarray:
        """备用简单向量化"""
        text = text.lower()
        words = re.findall(r'[a-z]+|[\u4e00-\u9fff]', text)
        
        vector = np.zeros(VECTOR_DIM)
        for word in words:
            h = hashlib.md5(word.encode()).hexdigest()
            idx = int(h, 16) % VECTOR_DIM
            vector[idx] += 1.0
        
        # 归一化
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        
        return vector

# ============================================================================
# FAISS-like 向量存储
# ============================================================================

class VectorMemoryStore:
    """
    本地向量存储 (NumPy + pickle，无需 FAISS/ChromaDB)
    """
    
    def __init__(self):
        self.embedder = EmbeddingModel()
        self.memories: Dict[str, MemoryEntry] = {}
        self.vectors: Optional[np.ndarray] = None  # shape: (n, dim)
        self.ids: List[str] = []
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
                
                # 加载向量矩阵
                if VECTORS_FILE.exists():
                    self.vectors = np.load(VECTORS_FILE)
                else:
                    self._rebuild_vectors()
                
                self.ids = list(self.memories.keys())
                print(f"[Memory] 📚 加载了 {len(self.memories)} 条记忆")
            except Exception as e:
                print(f"[Memory] ⚠️ 加载失败: {e}")
    
    def _rebuild_vectors(self):
        """重建向量矩阵"""
        if not self.memories:
            self.vectors = None
            return
        
        vectors = []
        for entry_id in self.ids:
            entry = self.memories[entry_id]
            if entry.vector is not None:
                vectors.append(entry.vector)
            else:
                # 重新生成向量
                entry.vector = self.embedder.embed(entry.content)
                vectors.append(entry.vector)
        
        if vectors:
            self.vectors = np.stack(vectors)
        else:
            self.vectors = None
    
    def _save(self):
        """保存到磁盘"""
        try:
            # 保存记忆数据
            data = [entry.to_dict() for entry in self.memories.values()]
            with open(MEMORY_FILE, 'wb') as f:
                pickle.dump(data, f)
            
            # 保存向量矩阵
            if self.vectors is not None:
                np.save(VECTORS_FILE, self.vectors)
            
            # 保存可读索引
            index = {
                "total": len(self.memories),
                "last_update": datetime.now().isoformat(),
                "model": EMBEDDING_MODEL if self.embedder.model else "simple",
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
            entry.vector = self.embedder.embed(entry.content)
            
            # 更新内存
            self.memories[entry.id] = entry
            self.ids.append(entry.id)
            
            # 更新向量矩阵
            new_vector = entry.vector.reshape(1, -1)
            if self.vectors is None:
                self.vectors = new_vector
            else:
                self.vectors = np.vstack([self.vectors, new_vector])
            
            # 持久化
            self._save()
            
            print(f"[Memory] ✅ 记忆已存储: {entry.id[:8]}...")
            return True
            
        except Exception as e:
            print(f"[Memory] ❌ 存储失败: {e}")
            return False
    
    def search_memory(
        self, 
        query: str, 
        top_k: int = 5,
        tags: Optional[List[str]] = None
    ) -> List[Dict]:
        """
        检索相关记忆 (余弦相似度)
        """
        if not self.memories or self.vectors is None:
            return []
        
        try:
            # 向量化查询
            query_vector = self.embedder.embed(query)
            query_vector = query_vector.reshape(1, -1)
            
            # 计算余弦相似度 (已归一化，点积 = 相似度)
            similarities = np.dot(self.vectors, query_vector.T).flatten()
            
            # 标签过滤
            valid_indices = []
            for i, entry_id in enumerate(self.ids):
                entry = self.memories[entry_id]
                if tags and not any(t in entry.tags for t in tags):
                    continue
                valid_indices.append(i)
            
            if not valid_indices:
                return []
            
            # 获取有效相似度
            valid_sims = [(i, similarities[i]) for i in valid_indices]
            valid_sims.sort(key=lambda x: x[1], reverse=True)
            
            # 构建结果
            results = []
            for idx, sim in valid_sims[:top_k]:
                if sim < SIMILARITY_THRESHOLD:
                    continue
                
                entry_id = self.ids[idx]
                entry = self.memories[entry_id]
                
                # 时间衰减
                timestamp = datetime.fromisoformat(entry.timestamp)
                age_days = (datetime.now() - timestamp).days
                decay_factor = max(0.5, 1 - (age_days / MEMORY_DECAY_DAYS))
                
                # 加权分数
                weighted_score = sim * decay_factor * (entry.importance / 3)
                
                results.append({
                    'id': entry.id,
                    'content': entry.content,
                    'similarity': float(sim),
                    'weighted_score': weighted_score,
                    'timestamp': entry.timestamp,
                    'tags': entry.tags,
                    'source': entry.source,
                    'importance': entry.importance,
                    'age_days': age_days
                })
            
            return results
            
        except Exception as e:
            print(f"[Memory] ❌ 检索失败: {e}")
            return []
    
    def get_stats(self) -> Dict:
        """获取统计"""
        return {
            "total_memories": len(self.memories),
            "db_path": str(MEMORY_FILE),
            "vectors_path": str(VECTORS_FILE),
            "embedding_model": EMBEDDING_MODEL if self.embedder.model else "simple-fallback",
            "vector_dim": VECTOR_DIM,
            "similarity_threshold": SIMILARITY_THRESHOLD
        }

# ============================================================================
# 脱水引擎
# ============================================================================

class DehydrationEngine:
    """脱水引擎：将完整任务上下文压缩至干货"""
    
    EXPLICIT_TRIGGERS = [
        "记住", "保存", "记下来", "别忘了", "存一下",
        "remember", "save this", "note that", "don't forget"
    ]
    
    TASK_COMPLETE_SIGNALS = [
        "搞定", "完成", "done", "finished", "解决了", "好了", "行", "ok"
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
        """脱水压缩"""
        result = cls._rule_based_dehydrate(full_context)
        if len(result) < 30:
            result = cls._fallback_dehydrate(full_context)
        return result
    
    @classmethod
    def _rule_based_dehydrate(cls, text: str) -> str:
        """基于规则的脱水"""
        lines = text.split('\n')
        key_lines = []
        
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
                    line = re.sub(r'^[\s•\-\*]+', '', line)
                    if line and line not in key_lines:
                        key_lines.append(line)
                    break
        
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
            
            keywords = ['配置', '设置', '方案', '解决', '代码', '命令', '配置为', '修改为', '设置为', '保存到']
            if any(kw in line for kw in keywords):
                line = re.sub(r'^[\s•\-\*]+', '', line)
                if line and line not in key_lines:
                    key_lines.append(line)
        
        if key_lines:
            return '\n'.join(f"• {line}" for line in key_lines[:5])
        
        non_empty = [l.strip() for l in lines if l.strip() and len(l.strip()) > 20]
        if non_empty:
            return '\n'.join(f"• {line[:100]}" for line in non_empty[:3])
        
        return "• 任务已完成，关键信息已记录"

# ============================================================================
# 记忆管理器主类
# ============================================================================

class MemoryManager:
    """长期记忆系统主控制器"""
    
    def __init__(self):
        self.store = VectorMemoryStore()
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
            vector=None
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
            vector=None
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
    
    parser = argparse.ArgumentParser(description="Banana 长期记忆系统 (Full Compatible)")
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
