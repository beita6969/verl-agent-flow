#!/bin/bash
# 自动监控和修复脚本 - 确保训练正确运行
# Auto Monitor and Fix Script - Ensure training runs correctly

LOG_FILE="/root/training_single_gpu.log"
TRAIN_SCRIPT="/root/train_verl_aflow_single_gpu.sh"
MONITOR_LOG="/root/monitor.log"

echo "========================================" | tee -a $MONITOR_LOG
echo "监控启动时间: $(date)" | tee -a $MONITOR_LOG
echo "========================================" | tee -a $MONITOR_LOG

while true; do
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] 检查训练状态..." | tee -a $MONITOR_LOG

    # 1. 检查训练进程是否在运行
    if ! ps aux | grep "python.*main_ppo" | grep -v grep > /dev/null; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] ⚠️  训练进程未运行!" | tee -a $MONITOR_LOG

        # 检查日志中的最后错误
        if [ -f "$LOG_FILE" ]; then
            LAST_ERROR=$(tail -100 "$LOG_FILE" | grep -i "error\|exception\|failed\|traceback" | tail -5)
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] 最后的错误信息:" | tee -a $MONITOR_LOG
            echo "$LAST_ERROR" | tee -a $MONITOR_LOG

            # 检查Flash Attention错误
            if echo "$LAST_ERROR" | grep -i "flash.*attn\|flashattention" > /dev/null; then
                echo "[$(date '+%Y-%m-%d %H:%M:%S')] 检测到Flash Attention错误,重新修复..." | tee -a $MONITOR_LOG

                # 停止所有进程
                pkill -9 -f "python.*main_ppo" 2>/dev/null
                pkill -9 -f "ray" 2>/dev/null
                ray stop --force 2>/dev/null
                sleep 5

                # 清理Python缓存
                find /root/verl-agent -name "*.pyc" -delete 2>/dev/null
                find /root/verl-agent -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null

                echo "[$(date '+%Y-%m-%d %H:%M:%S')] 清理完成,重启训练..." | tee -a $MONITOR_LOG
            fi
        fi

        # 重启训练
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] 重新启动训练..." | tee -a $MONITOR_LOG
        nohup bash "$TRAIN_SCRIPT" > /dev/null 2>&1 &
        sleep 30

    else
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✓ 训练进程正常运行" | tee -a $MONITOR_LOG

        # 检查是否卡住(日志无更新)
        if [ -f "$LOG_FILE" ]; then
            LAST_MOD=$(stat -f %m "$LOG_FILE" 2>/dev/null || stat -c %Y "$LOG_FILE" 2>/dev/null)
            CURRENT_TIME=$(date +%s)
            TIME_DIFF=$((CURRENT_TIME - LAST_MOD))

            # 如果日志超过10分钟没更新,认为可能卡住
            if [ $TIME_DIFF -gt 600 ]; then
                echo "[$(date '+%Y-%m-%d %H:%M:%S')] ⚠️  日志超过10分钟无更新,检查是否卡住..." | tee -a $MONITOR_LOG
                tail -50 "$LOG_FILE" | tee -a $MONITOR_LOG

                # 检查Ray状态
                if ! ray status 2>&1 | grep -i "running" > /dev/null; then
                    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Ray可能出现问题,重启训练..." | tee -a $MONITOR_LOG
                    pkill -9 -f "python.*main_ppo"
                    ray stop --force
                    sleep 10
                    nohup bash "$TRAIN_SCRIPT" > /dev/null 2>&1 &
                fi
            else
                echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✓ 日志正常更新 (${TIME_DIFF}秒前)" | tee -a $MONITOR_LOG
            fi

            # 显示训练进度
            LATEST_PROGRESS=$(tail -20 "$LOG_FILE" | grep -i "epoch\|step\|batch\|loss" | tail -3)
            if [ -n "$LATEST_PROGRESS" ]; then
                echo "[$(date '+%Y-%m-%d %H:%M:%S')] 最新进度:" | tee -a $MONITOR_LOG
                echo "$LATEST_PROGRESS" | tee -a $MONITOR_LOG
            fi
        fi

        # 检查GPU使用
        GPU_INFO=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null)
        if [ -n "$GPU_INFO" ]; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU状态: $GPU_INFO" | tee -a $MONITOR_LOG
        fi
    fi

    echo "---" | tee -a $MONITOR_LOG

    # 每2分钟检查一次
    sleep 120
done
