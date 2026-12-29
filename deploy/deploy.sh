#!/usr/bin/env bash
# 本地一键部署脚本：打包代码与演示数据 -> 上传云服务器 -> 执行服务器端自动化部署
#
# 用法（在项目根目录，Git Bash / Linux / macOS）：
#   bash deploy/deploy.sh 101.37.234.52                    # 首次部署（含向量重建）
#   bash deploy/deploy.sh 101.37.234.52 --skip-vectors     # 仅更新代码，不重建向量
#   bash deploy/deploy.sh 101.37.234.52 --no-data          # 只更新代码，不覆盖服务器数据库/演示数据
#   bash deploy/deploy.sh 101.37.234.52 --rollback         # 回滚服务器到上一版本
#
# 说明：除 --no-data 外的参数会透传给服务器端的 server_setup.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVER="${1:-101.37.234.52}"
if [[ $# -gt 0 ]]; then shift; fi
SSH_OPTS="-o BatchMode=yes -o StrictHostKeyChecking=accept-new -i $HOME/.ssh/id_ed25519"
STAGING="$ROOT/.deploy_staging"
REMOTE_STAGING="/opt/zhanggui-zhiku_staging"

log() { echo "[$(date '+%F %T')] $*"; }
die() { echo "[ERROR] $*" >&2; exit 1; }

cd "$ROOT"
[[ -f .env ]] || die "缺少本地 .env（需要从中提取 API 密钥）"

# 摘出 --no-data，其余参数透传给 server_setup.sh
NO_DATA=0
PASS_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--no-data" ]]; then NO_DATA=1; else PASS_ARGS+=("$arg"); fi
done
# --no-data 使用独立打包目录，避免混入上次完整部署残留的数据文件
if [[ "$NO_DATA" -eq 1 ]]; then
  STAGING="$ROOT/.deploy_staging_code"
fi

# 回滚无需重新打包
if [[ " $* " == *" --rollback "* ]]; then
  log "执行服务器回滚..."
  ssh $SSH_OPTS "root@${SERVER}" "bash ${REMOTE_STAGING}/deploy/server_setup.sh --public-ip ${SERVER} --rollback"
  exit 0
fi

PY="$ROOT/.venv/Scripts/python.exe"
[[ -x "$PY" ]] || PY="$ROOT/.venv/bin/python"
[[ -x "$PY" ]] || die "找不到项目虚拟环境 Python"

if [[ "$NO_DATA" -eq 0 ]]; then
  log "1/5 导出演示切片元数据..."
  "$PY" deploy/export_demo_chunks.py
else
  log "1/5 跳过演示切片导出（--no-data）"
fi

log "2/5 准备上传包..."
# 采用覆盖式打包，不做批量 rm -rf，避免触发文件删除保护
mkdir -p "$STAGING/app" "$STAGING/deploy" "$STAGING/data" "$STAGING/local_storage/knowledge-base-files"

cp -a app/. "$STAGING/app/"
cp -a start_all.py "$STAGING/"
cp -a prompts "$STAGING/"
cp -a deploy/requirements.cloud.txt deploy/env.cloud.example deploy/server_setup.sh \
      deploy/rebuild_vectors.py deploy/export_demo_chunks.py \
      deploy/verify.py "$STAGING/deploy/"

if [[ "$NO_DATA" -eq 0 ]]; then
  cp -a deploy/demo_chunks.json "$STAGING/deploy/"
  cp -a data/tenant.db "$STAGING/data/"

  # 只打包当前演示知识库涉及的原文与图片，避免上传历史大文件
  for kb in kb_ff535e17 kb_e680e20e; do
    if [[ -d "local_storage/knowledge-base-files/upload-images/kb/$kb" ]]; then
      mkdir -p "$STAGING/local_storage/knowledge-base-files/upload-images/kb"
      cp -a "local_storage/knowledge-base-files/upload-images/kb/$kb" "$STAGING/local_storage/knowledge-base-files/upload-images/kb/"
    fi
    if [[ -d "local_storage/knowledge-base-files/pdf_files/kb/$kb" ]]; then
      mkdir -p "$STAGING/local_storage/knowledge-base-files/pdf_files/kb"
      cp -a "local_storage/knowledge-base-files/pdf_files/kb/$kb" "$STAGING/local_storage/knowledge-base-files/pdf_files/kb/"
    fi
  done
fi
# 从本地 .env 提取密钥写入临时文件（不打印明文，上传后立即从服务器删除）
python3 - "$ROOT/.env" "$STAGING/deploy/cloud_secrets.env" <<'PY'
import sys, pathlib
src = pathlib.Path(sys.argv[1])
dst = pathlib.Path(sys.argv[2])
keys = ["DASHSCOPE_API_KEY", "OPENAI_API_KEY", "MINERU_API_TOKEN", "NEO4J_PASSWORD", "MINIO_ACCESS_KEY", "MINIO_SECRET_KEY"]
vals = {}
for line in src.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
lines = [f"{k}={vals.get(k, '')}" for k in keys]
dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("已提取云端所需配置项（密钥内容不显示）")
PY

log "3/5 上传至 ${SERVER}..."
tar -czf "$ROOT/.deploy_staging.tar.gz" -C "$STAGING" .
scp $SSH_OPTS "$ROOT/.deploy_staging.tar.gz" "root@${SERVER}:/opt/zhanggui-zhiku_upload.tar.gz"

log "4/5 服务器端部署..."
ssh $SSH_OPTS "root@${SERVER}" \
  "rm -rf ${REMOTE_STAGING} && mkdir -p ${REMOTE_STAGING} && \
   tar -xzf /opt/zhanggui-zhiku_upload.tar.gz -C ${REMOTE_STAGING} && \
   chmod +x ${REMOTE_STAGING}/deploy/server_setup.sh && \
   bash ${REMOTE_STAGING}/deploy/server_setup.sh --public-ip ${SERVER} ${PASS_ARGS[*]}"

log "5/5 清理服务器临时包..."
ssh $SSH_OPTS "root@${SERVER}" "rm -f /opt/zhanggui-zhiku_upload.tar.gz"
log "全部完成"
