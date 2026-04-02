#!/bin/bash

# 监控数学知识库生成进度

OUTPUT_FILE="/tmp/claude-1000/-home-libing-kk-Projects-kk-AILab/tasks/bv9t750m0.output"

echo "监控数学知识库生成进度..."
echo "按 Ctrl+C 退出监控"
echo ""

while true; do
    clear
    echo "=========================================="
    echo "数学知识库生成进度"
    echo "=========================================="
    echo ""

    # 显示最后 30 行
    tail -30 "$OUTPUT_FILE" 2>/dev/null || echo "等待输出..."

    echo ""
    echo "=========================================="
    echo "统计信息"
    echo "=========================================="

    # 统计成功和失败数量
    SUCCESS=$(grep -c "✅ 成功生成" "$OUTPUT_FILE" 2>/dev/null || echo "0")
    FAILED=$(grep -c "❌" "$OUTPUT_FILE" 2>/dev/null || echo "0")

    echo "成功: $SUCCESS 篇"
    echo "失败: $FAILED 篇"
    echo ""
    echo "刷新时间: $(date '+%H:%M:%S')"

    sleep 5
done
