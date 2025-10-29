#!/usr/bin/env python
import nltk
import sys

print("开始下载NLTK数据包...")
print("这可能需要几分钟时间，请耐心等待...")

try:
    print("正在下载 punkt tokenizer...")
    nltk.download('punkt', quiet=False)
    print("✓ punkt 下载完成")
    
    print("\n正在下载 wordnet 词形还原器...")
    nltk.download('wordnet', quiet=False)
    print("✓ wordnet 下载完成")
    
    print("\n所有NLTK数据包下载完成！")
    sys.exit(0)
except Exception as e:
    print(f"下载失败: {e}")
    print("\n请检查网络连接，或使用代理/镜像源")
    sys.exit(1)

