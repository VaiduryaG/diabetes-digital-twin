#!/usr/bin/env python3
"""
糖尿病数字孪生系统 - 一键启动脚本

使用方法：
    python run_dashboard.py

功能：
    自动调用 Streamlit 运行 dashboard/app.py
    无需手动输入 streamlit 命令
"""

import os
import sys
import subprocess
from pathlib import Path


def main():
    """启动 Dashboard"""

    # 获取项目根目录（本脚本所在目录）
    project_root = Path(__file__).parent.absolute()

    # 切换到项目根目录
    os.chdir(project_root)

    # 检查 app.py 是否存在
    app_path = project_root / "dashboard" / "app.py"
    if not app_path.exists():
        print(f"❌ 错误：找不到 {app_path}")
        print("请确保 dashboard/app.py 文件存在")
        sys.exit(1)

    # 构建启动命令
    python_exe = sys.executable
    cmd = [python_exe, "-m", "streamlit", "run", str(app_path)]

    print("=" * 60)
    print("🏥 糖尿病数字孪生与精准防控系统")
    print("=" * 60)
    print(f"📁 项目目录: {project_root}")
    print(f"🎯 启动文件: {app_path}")
    print("=" * 60)
    print("正在启动 Streamlit 服务...")
    print("")

    try:
        # 启动 Streamlit
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n👋 服务已停止")
    except Exception as e:
        print(f"❌ 启动失败: {e}")
        print("\n请检查：")
        print("1. 是否已安装 streamlit: pip install streamlit")
        print("2. 是否在正确的虚拟环境中")
        sys.exit(1)


if __name__ == "__main__":
    main()
