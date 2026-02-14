#!/usr/bin/env python3
"""
Banana 长期记忆自动处理器
由 Heartbeat/Cron 调用，处理待保存的记忆
"""

import json
import sys
from pathlib import Path
from datetime import datetime

# 添加 workspace 到路径
sys.path.insert(0, str(Path.home() / ".openclaw" / "workspace"))

try:
    from memory_manager_lite import MemoryManager
except ImportError:
    print("[Memory Processor] ❌ memory_manager_lite 未找到")
    sys.exit(1)

PENDING_FILE = Path.home() / ".openclaw" / "workspace" / ".pending_memory.json"

def process_pending_memories():
    """处理待保存的记忆"""
    if not PENDING_FILE.exists():
        return 0
    
    try:
        with open(PENDING_FILE, 'r', encoding='utf-8') as f:
            pending = json.load(f)
        
        if not pending:
            return 0
        
        manager = MemoryManager()
        saved_count = 0
        
        for item in pending:
            try:
                manager.explicit_save(
                    content=item.get("content", ""),
                    tags=item.get("tags", ["auto"])
                )
                saved_count += 1
            except Exception as e:
                print(f"[Memory Processor] ❌ 保存失败: {e}")
        
        # 清空待处理列表
        PENDING_FILE.unlink()
        
        print(f"[Memory Processor] ✅ 已保存 {saved_count} 条记忆")
        return saved_count
        
    except Exception as e:
        print(f"[Memory Processor] ❌ 处理失败: {e}")
        return 0

def search_and_inject(query: str) -> str:
    """检索记忆并返回注入文本"""
    try:
        manager = MemoryManager()
        context = manager.inject_memory(query, max_memories=3)
        return context
    except Exception as e:
        print(f"[Memory Processor] ❌ 检索失败: {e}")
        return ""

def get_stats():
    """获取记忆库统计"""
    try:
        manager = MemoryManager()
        stats = manager.stats()
        return stats
    except Exception as e:
        print(f"[Memory Processor] ❌ 获取统计失败: {e}")
        return {}

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["process", "inject", "stats"])
    parser.add_argument("--query", "-q", help="查询内容")
    
    args = parser.parse_args()
    
    if args.action == "process":
        count = process_pending_memories()
        sys.exit(0 if count >= 0 else 1)
    
    elif args.action == "inject":
        if not args.query:
            print("错误: --query 是必需的")
            sys.exit(1)
        context = search_and_inject(args.query)
        print(context)
    
    elif args.action == "stats":
        stats = get_stats()
        print(json.dumps(stats, indent=2))
