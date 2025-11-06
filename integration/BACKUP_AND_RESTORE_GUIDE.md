# 📦 备份和恢复指南 (Backup and Restore Guide)

**创建时间**: 2025-11-06
**状态**: ✅ 所有关键文件已本地备份

---

## ✅ 已备份的关键文件清单

### 1. 训练脚本 (Training Scripts)
| 文件 | 位置 | 大小 | 说明 |
|------|------|------|------|
| `train_verl_aflow_single_gpu.sh` | `integration/` | 3.1KB | 单GPU训练脚本 |
| `monitor_and_fix.sh` | `integration/` | 4.0KB | 自动监控修复脚本 |

### 2. 修补的源代码 (Patched Source Code)
| 文件 | 位置 | 大小 | 说明 |
|------|------|------|------|
| `fsdp_workers_patched_eager.py` | `integration/` | 71KB | verl修补版 (eager attention) |
| `dp_actor_patched.py` | `integration/` | 22KB | actor修补版 |

### 3. REAL Workflow实现
| 文件 | 位置 | 说明 |
|------|------|------|
| `gsm8k_workflow_real_simplified.py` | 上级目录 | REAL OpenAI workflow (完整实现) |
| `config2.yaml` | 上级目录 | OpenAI API配置 |

### 4. 文档 (Documentation)
| 文件 | 位置 | 说明 |
|------|------|------|
| `GOODNIGHT_SUMMARY.md` | `integration/` | 晚安总结 |
| `OVERNIGHT_MONITORING_REPORT.md` | `integration/` | 监控报告 |
| `REAL_WORKFLOW_IMPLEMENTATION.md` | 上级目录 | Workflow实现文档 |
| `BACKUP_AND_RESTORE_GUIDE.md` | `integration/` | 本文档 |

### 5. 集成代码 (Integration Code)
所有在 `integration/` 目录下的完整项目文件:
- `aflow_verl_integration/` - AFlow + VERL集成
- `data_pipeline/` - 数据处理管道
- `agentflow_upgrade/` - AgentFlow升级
- `examples/` - 示例脚本

---

## 🔄 恢复到服务器的步骤

### 方案1: 使用SCP批量上传

```bash
# 1. 上传训练脚本
sshpass -p 'KOBgWIJ8e4Vs' scp -P 13471 \
  "/Users/zhangmingda/Desktop/claude 2/integration/train_verl_aflow_single_gpu.sh" \
  root@2.tcp.ngrok.io:/root/

# 2. 上传监控脚本
sshpass -p 'KOBgWIJ8e4Vs' scp -P 13471 \
  "/Users/zhangmingda/Desktop/claude 2/integration/monitor_and_fix.sh" \
  root@2.tcp.ngrok.io:/root/

# 3. 上传REAL workflow
sshpass -p 'KOBgWIJ8e4Vs' scp -P 13471 \
  "/Users/zhangmingda/Desktop/claude 2/gsm8k_workflow_real_simplified.py" \
  root@2.tcp.ngrok.io:/root/gsm8k_workflow.py

# 4. 上传OpenAI配置
sshpass -p 'KOBgWIJ8e4Vs' scp -P 13471 \
  "/Users/zhangmingda/Desktop/claude 2/config2.yaml" \
  root@2.tcp.ngrok.io:/root/

# 5. 上传修补的verl代码
sshpass -p 'KOBgWIJ8e4Vs' scp -P 13471 \
  "/Users/zhangmingda/Desktop/claude 2/integration/fsdp_workers_patched_eager.py" \
  root@2.tcp.ngrok.io:/root/verl-agent/verl/workers/fsdp_workers.py

# 6. 设置执行权限
sshpass -p 'KOBgWIJ8e4Vs' ssh -p 13471 root@2.tcp.ngrok.io \
  "chmod +x /root/train_verl_aflow_single_gpu.sh /root/monitor_and_fix.sh"
```

### 方案2: 一键恢复脚本

创建 `restore_to_server.sh`:

```bash
#!/bin/bash
# 一键恢复所有文件到服务器

SERVER="root@2.tcp.ngrok.io"
PORT="13471"
PASS="KOBgWIJ8e4Vs"
LOCAL_BASE="/Users/zhangmingda/Desktop/claude 2"

echo "=== 开始恢复文件到服务器 ==="

# 1. 训练脚本
echo "上传训练脚本..."
sshpass -p "$PASS" scp -P $PORT \
  "$LOCAL_BASE/integration/train_verl_aflow_single_gpu.sh" \
  $SERVER:/root/

# 2. 监控脚本
echo "上传监控脚本..."
sshpass -p "$PASS" scp -P $PORT \
  "$LOCAL_BASE/integration/monitor_and_fix.sh" \
  $SERVER:/root/

# 3. REAL workflow
echo "上传REAL workflow..."
sshpass -p "$PASS" scp -P $PORT \
  "$LOCAL_BASE/gsm8k_workflow_real_simplified.py" \
  $SERVER:/root/gsm8k_workflow.py

# 4. OpenAI配置
echo "上传OpenAI配置..."
sshpass -p "$PASS" scp -P $PORT \
  "$LOCAL_BASE/config2.yaml" \
  $SERVER:/root/

# 5. 修补的verl代码
echo "上传修补的verl代码..."
sshpass -p "$PASS" ssh -p $PORT $SERVER "mkdir -p /root/verl-agent/verl/workers"
sshpass -p "$PASS" scp -P $PORT \
  "$LOCAL_BASE/integration/fsdp_workers_patched_eager.py" \
  $SERVER:/root/verl-agent/verl/workers/fsdp_workers.py

# 6. 设置权限
echo "设置执行权限..."
sshpass -p "$PASS" ssh -p $PORT $SERVER \
  "chmod +x /root/train_verl_aflow_single_gpu.sh /root/monitor_and_fix.sh"

# 7. 验证
echo ""
echo "=== 验证文件 ==="
sshpass -p "$PASS" ssh -p $PORT $SERVER "
ls -lh /root/train_verl_aflow_single_gpu.sh
ls -lh /root/monitor_and_fix.sh
ls -lh /root/gsm8k_workflow.py
ls -lh /root/config2.yaml
grep -c 'eager' /root/verl-agent/verl/workers/fsdp_workers.py
"

echo ""
echo "✅ 恢复完成！"
```

---

## 🚀 重新启动训练

恢复文件后，重新启动训练:

```bash
ssh -p 13471 root@2.tcp.ngrok.io
# 密码: KOBgWIJ8e4Vs

# 1. 清理旧进程
pkill -9 -f "python.*main_ppo"
ray stop --force

# 2. 清理Python缓存
find /root/verl-agent -name "*.pyc" -delete
find /root/verl-agent -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null

# 3. 启动训练
bash /root/train_verl_aflow_single_gpu.sh

# 4. 监控日志
tail -f /root/training_single_gpu.log
```

---

## 📋 关键修改总结

### 1. verl源代码修改
**文件**: `/root/verl-agent/verl/workers/fsdp_workers.py`

**修改内容**:
```python
# 3处修改: flash_attention_2 → eager

# Line 210:
actor_model_config = AutoConfig.from_pretrained(
    local_path,
    trust_remote_code=trust_remote_code,
    attn_implementation="eager"  # 改为eager
)

# Line 872:
critic_model_config = AutoConfig.from_pretrained(
    local_path,
    attn_implementation="eager",  # 改为eager
    trust_remote_code=...
)

# Line 1196:
attn_implementation="eager"  # 改为eager
```

### 2. 训练配置
**单GPU配置**:
- 移除torchrun
- CUDA_VISIBLE_DEVICES=0
- WORLD_SIZE=1
- 禁用Flash Attention环境变量

### 3. REAL Workflow
**完整实现**:
- OpenAI AsyncClient
- Multi-step: Generate → Ensemble → Code
- 真实API调用 (gpt-4o-mini)
- Cost tracking

---

## 🔍 验证检查清单

恢复后验证:

```bash
# 1. 检查文件存在
✅ /root/train_verl_aflow_single_gpu.sh
✅ /root/monitor_and_fix.sh
✅ /root/gsm8k_workflow.py
✅ /root/config2.yaml
✅ /root/verl-agent/verl/workers/fsdp_workers.py

# 2. 检查verl代码修补
grep "attn_implementation=\"eager\"" /root/verl-agent/verl/workers/fsdp_workers.py
# 应该返回3行

# 3. 检查workflow
python3 -c "from gsm8k_workflow import GSM8KWorkflow; print('OK')"

# 4. 检查可执行权限
ls -l /root/train_verl_aflow_single_gpu.sh | grep "x"
```

---

## 💾 本地备份位置摘要

```
/Users/zhangmingda/Desktop/claude 2/
├── integration/
│   ├── train_verl_aflow_single_gpu.sh       ✅ 训练脚本
│   ├── monitor_and_fix.sh                   ✅ 监控脚本
│   ├── fsdp_workers_patched_eager.py        ✅ verl修补
│   ├── dp_actor_patched.py                  ✅ actor修补
│   ├── GOODNIGHT_SUMMARY.md                 ✅ 晚安总结
│   ├── OVERNIGHT_MONITORING_REPORT.md       ✅ 监控报告
│   ├── BACKUP_AND_RESTORE_GUIDE.md          ✅ 本指南
│   ├── aflow_verl_integration/              ✅ 集成代码
│   ├── data_pipeline/                       ✅ 数据管道
│   └── examples/                            ✅ 示例
├── gsm8k_workflow_real_simplified.py        ✅ REAL workflow
├── config2.yaml                             ✅ OpenAI配置
└── REAL_WORKFLOW_IMPLEMENTATION.md          ✅ 实现文档
```

---

## 🎯 重要提示

1. ✅ **所有修改都已备份** - 可以随时恢复
2. ✅ **REAL workflow已保存** - 完整OpenAI集成
3. ✅ **verl修补已保存** - eager attention版本
4. ✅ **训练脚本已保存** - 单GPU配置
5. ✅ **文档已创建** - 完整的操作指南

---

**备份状态**: ✅ 完整
**恢复方法**: 见上方步骤
**支持**: 所有文件都在本地,可随时恢复

---

**创建时间**: 2025-11-06
**最后更新**: 2025-11-06
