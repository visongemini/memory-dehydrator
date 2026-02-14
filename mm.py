#!/opt/homebrew/bin/python3.11
"""
Memory Manager wrapper for Python 3.11
使用 Python 3.11 运行 Full 版记忆系统
"""

import sys
import os

# 切换到工作目录
os.chdir(os.path.expanduser("~/.openclaw/workspace"))

# 导入并运行
from memory_manager import main

if __name__ == "__main__":
    main()
