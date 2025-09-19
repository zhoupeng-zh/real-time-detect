# -*- coding: utf-8 -*-
"""
测试运行器
用于运行项目中的所有测试
"""

import sys
import os
import subprocess
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def run_unit_tests():
    """运行单元测试"""
    print("=" * 60)
    print("运行单元测试")
    print("=" * 60)
    
    unit_test_dir = Path(__file__).parent / "unit_tests"
    test_files = list(unit_test_dir.glob("test_*.py"))
    
    if not test_files:
        print("未找到单元测试文件")
        return
    
    for test_file in test_files:
        print(f"\n运行测试: {test_file.name}")
        print("-" * 40)
        try:
            result = subprocess.run([sys.executable, str(test_file)], 
                                  capture_output=True, text=True, cwd=project_root)
            
            if result.returncode == 0:
                print("✅ 测试通过")
                if result.stdout:
                    print(result.stdout)
            else:
                print("❌ 测试失败")
                if result.stderr:
                    print(result.stderr)
                if result.stdout:
                    print(result.stdout)
        except Exception as e:
            print(f"❌ 运行测试时出错: {e}")


def run_integration_tests():
    """运行集成测试"""
    print("=" * 60)
    print("运行集成测试")
    print("=" * 60)
    
    integration_test_dir = Path(__file__).parent / "integration_tests"
    test_files = list(integration_test_dir.glob("test_*.py"))
    
    if not test_files:
        print("未找到集成测试文件")
        return
    
    for test_file in test_files:
        print(f"\n运行测试: {test_file.name}")
        print("-" * 40)
        try:
            result = subprocess.run([sys.executable, str(test_file)], 
                                  capture_output=True, text=True, cwd=project_root)
            
            if result.returncode == 0:
                print("✅ 测试通过")
                if result.stdout:
                    print(result.stdout)
            else:
                print("❌ 测试失败")
                if result.stderr:
                    print(result.stderr)
                if result.stdout:
                    print(result.stdout)
        except Exception as e:
            print(f"❌ 运行测试时出错: {e}")


def run_functional_tests():
    """运行功能测试"""
    print("=" * 60)
    print("运行功能测试")
    print("=" * 60)
    
    functional_test_dir = Path(__file__).parent / "functional_tests"
    test_files = list(functional_test_dir.glob("test_*.py"))
    
    if not test_files:
        print("未找到功能测试文件")
        return
    
    for test_file in test_files:
        print(f"\n运行测试: {test_file.name}")
        print("-" * 40)
        try:
            result = subprocess.run([sys.executable, str(test_file)], 
                                  capture_output=True, text=True, cwd=project_root)
            
            if result.returncode == 0:
                print("✅ 测试通过")
                if result.stdout:
                    print(result.stdout)
            else:
                print("❌ 测试失败")
                if result.stderr:
                    print(result.stderr)
                if result.stdout:
                    print(result.stdout)
        except Exception as e:
            print(f"❌ 运行测试时出错: {e}")


def run_all_tests():
    """运行所有测试"""
    print("🚀 开始运行所有测试...")
    print()
    
    run_unit_tests()
    print()
    run_integration_tests()
    print()
    run_functional_tests()
    
    print()
    print("🎉 所有测试运行完成!")


def main():
    """主函数"""
    if len(sys.argv) > 1:
        test_type = sys.argv[1].lower()
        if test_type == "unit":
            run_unit_tests()
        elif test_type == "integration":
            run_integration_tests()
        elif test_type == "functional":
            run_functional_tests()
        else:
            print("用法: python run_tests.py [unit|integration|functional]")
    else:
        run_all_tests()


if __name__ == "__main__":
    main()