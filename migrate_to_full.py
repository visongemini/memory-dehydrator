#!/opt/homebrew/bin/python3.11
"""
迁移脚本：将 Lite 版记忆迁移到 Full 版
重新生成 384 维向量
"""

import pickle
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

WORKSPACE_DIR = Path.home() / ".openclaw" / "workspace"
MEMORY_DB_DIR = WORKSPACE_DIR / "memory_db"

# 加载模型
print("🔽 加载 embedding 模型...")
model_path = WORKSPACE_DIR / "models" / "all-MiniLM-L6-v2"
model = SentenceTransformer(str(model_path))
print("✅ 模型加载完成")

# 读取 Lite 版记忆
print("\n📖 读取 Lite 版记忆...")
with open(MEMORY_DB_DIR / "memories.pkl", 'rb') as f:
    lite_memories = pickle.load(f)

print(f"找到 {len(lite_memories)} 条记忆")

# 转换为 Full 版格式
full_memories = []
vectors = []

for mem in lite_memories:
    print(f"\n🔄 迁移: {mem['id'][:8]}...")
    
    # 重新生成 384 维向量
    embedding = model.encode(mem['content'], convert_to_numpy=True)
    
    # 更新记忆条目
    mem['vector'] = embedding.tolist()
    full_memories.append(mem)
    vectors.append(embedding)
    
    print(f"   内容: {mem['content'][:50]}...")
    print(f"   新向量维度: {embedding.shape}")

# 保存到 Full 版格式
print("\n💾 保存到 Full 版...")

# 保存记忆数据
with open(MEMORY_DB_DIR / "memories_full.pkl", 'wb') as f:
    pickle.dump(full_memories, f)

# 保存向量矩阵
if vectors:
    vectors_matrix = np.stack(vectors)
    np.save(MEMORY_DB_DIR / "vectors_full.npy", vectors_matrix)
    print(f"✅ 向量矩阵: {vectors_matrix.shape}")

# 保存索引
import json
from datetime import datetime

index = {
    "total": len(full_memories),
    "last_update": datetime.now().isoformat(),
    "model": "all-MiniLM-L6-v2",
    "memories": [
        {
            "id": m['id'],
            "timestamp": m['timestamp'],
            "tags": m['tags'],
            "content_preview": m['content'][:100] + "..." if len(m['content']) > 100 else m['content']
        }
        for m in full_memories
    ]
}
with open(MEMORY_DB_DIR / "index_full.json", 'w', encoding='utf-8') as f:
    json.dump(index, f, ensure_ascii=False, indent=2)

print(f"\n✅ 迁移完成！共 {len(full_memories)} 条记忆")
print(f"📁 数据保存到:")
print(f"   - {MEMORY_DB_DIR / 'memories_full.pkl'}")
print(f"   - {MEMORY_DB_DIR / 'vectors_full.npy'}")
print(f"   - {MEMORY_DB_DIR / 'index_full.json'}")
