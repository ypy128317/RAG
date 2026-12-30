#!/usr/bin/env bash
# 服务器端一键部署脚本（幂等，可重复执行）
# 由本地 deploy/deploy.sh 通过 SSH 调用，也可在服务器手动执行：
#   bash /opt/zhanggui-zhiku/deploy/server_setup.sh --public-ip 101.37.234.52
# 参数：
#   --public-ip IP          公网 IP（用于 .env 中的 CORS 与图片 URL）
#   --rebuild-vectors       强制重建 Milvus 向量（默认首次部署自动重建）
#   --skip-vectors          跳过向量重建
#   --staging DIR           代码暂存目录（默认 /opt/zhanggui-zhiku_staging，CI 传入 gha 暂存目录）
#   --rollback              回滚到上一个备份

set -euo pipefail

APP_DIR="/opt/zhanggui-zhiku"
STAGING_DIR="/opt/zhanggui-zhiku_staging"
BACKUP_DIR="/opt/zhanggui-zhiku_backups"
SERVICE_NAME="zhanggui-zhiku"
PUBLIC_IP=""
REBUILD="auto"
DO_ROLLBACK=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --public-ip) PUBLIC_IP="$2"; shift 2 ;;
    --staging) STAGING_DIR="$2"; shift 2 ;;
    --rebuild-vectors) REBUILD="yes"; shift ;;
    --skip-vectors) REBUILD="no"; shift ;;
    --rollback) DO_ROLLBACK=1; shift ;;
    *) echo "未知参数: $1"; exit 1 ;;
  esac
done

log() { echo "[$(date '+%F %T')] $*"; }
die() { echo "[ERROR] $*" >&2; exit 1; }

if [[ -z "$PUBLIC_IP" ]]; then
  PUBLIC_IP="$(curl -s --max-time 5 https://api.ipify.org || echo '')"
fi
[[ -n "$PUBLIC_IP" ]] || die "无法确定公网 IP，请显式传入 --public-ip"

mkdir -p "$BACKUP_DIR"

stop_service() {
  systemctl stop "$SERVICE_NAME" 2>/dev/null || true
  sleep 1
}

start_service() {
  systemctl daemon-reload
  systemctl enable "$SERVICE_NAME" >/dev/null 2>&1 || true
  systemctl restart "$SERVICE_NAME"
}

health_check() {
  local ok=0
  for i in $(seq 1 40); do
    if curl -fsS --max-time 2 http://127.0.0.1:8010/import.html >/dev/null \
       && curl -fsS --max-time 2 http://127.0.0.1:8001/chat.html >/dev/null \
       && curl -fsS --max-time 2 http://127.0.0.1:9000/health >/dev/null; then
      ok=1
      break
    fi
    sleep 2
  done
  [[ "$ok" == "1" ]] || die "健康检查失败，查看日志：journalctl -u $SERVICE_NAME -n 80"
}

# ---------- 回滚 ----------
if [[ "$DO_ROLLBACK" == "1" ]]; then
  latest="$(ls -1t "$BACKUP_DIR"/*.tar.gz 2>/dev/null | head -1 || true)"
  [[ -n "$latest" ]] || die "没有可回滚的备份"
  stop_service
  log "回滚：$latest"
  tar -xzf "$latest" -C "$APP_DIR"
  start_service
  health_check
  log "回滚完成"
  exit 0
fi

[[ -d "$STAGING_DIR" ]] || die "缺少上传目录 $STAGING_DIR，请先运行本地部署脚本"

# ---------- 备份当前版本 ----------
if [[ -d "$APP_DIR" ]]; then
  ts="$(date +%Y%m%d_%H%M%S)"
  backup="$BACKUP_DIR/${ts}.tar.gz"
  log "备份当前版本 -> $backup"
  tar -czf "$backup" -C "$APP_DIR" \
    app deploy data start_all.py .env milvus_lite.db local_storage 2>/dev/null || true
  # 只保留最近 5 份备份
  ls -1t "$BACKUP_DIR"/*.tar.gz 2>/dev/null | tail -n +6 | xargs -r rm -f
else
  mkdir -p "$APP_DIR"
fi

stop_service

# ---------- 同步代码与演示数据 ----------
log "同步代码与数据..."
mkdir -p "$APP_DIR" "$APP_DIR/data" "$APP_DIR/logs" "$APP_DIR/cache" "$APP_DIR/output"
cp -a "$STAGING_DIR/app" "$STAGING_DIR/deploy" "$STAGING_DIR/start_all.py" "$STAGING_DIR/prompts" "$APP_DIR/"
if [[ -f "$STAGING_DIR/data/tenant.db" ]]; then
  cp -a "$STAGING_DIR/data/tenant.db" "$APP_DIR/data/"
fi
if [[ -d "$STAGING_DIR/local_storage" ]]; then
  mkdir -p "$APP_DIR/local_storage"
  cp -a "$STAGING_DIR/local_storage/." "$APP_DIR/local_storage/"
fi
if [[ -f "$STAGING_DIR/deploy/demo_chunks.json" ]]; then
  REBUILD="yes"  # 附带了切片元数据，默认重建向量
fi

# ---------- 安装 uv 与 Python 3.11 ----------
if ! command -v uv >/dev/null 2>&1; then
  log "安装 uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
export PATH="$HOME/.local/bin:$PATH"
if ! uv python list --only-installed 2>/dev/null | grep -q "3.11"; then
  log "安装 Python 3.11..."
  uv python install 3.11
fi

# ---------- 创建虚拟环境与安装精简依赖 ----------
if [[ ! -x "$APP_DIR/.venv/bin/python" ]]; then
  log "创建虚拟环境..."
  uv venv --python 3.11 "$APP_DIR/.venv"
fi
log "安装云端精简依赖（清华镜像）..."
uv pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --python "$APP_DIR/.venv/bin/python" -r "$APP_DIR/deploy/requirements.cloud.txt"

# ---------- 生成云端 .env ----------
log "生成云端 .env（公网 IP: $PUBLIC_IP）..."
python3 - "$APP_DIR" "$PUBLIC_IP" <<'PY'
import os, sys, pathlib
app_dir = pathlib.Path(sys.argv[1])
public_ip = sys.argv[2]
tpl = (app_dir / "deploy" / "env.cloud.example").read_text(encoding="utf-8")
secrets_path = app_dir / "deploy" / "cloud_secrets.env"
secrets = {}
if secrets_path.exists():
    for line in secrets_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            secrets[k.strip()] = v.strip()

def inject(key, default=""):
    return secrets.get(key) or os.getenv(key) or default

mapping = {
    "__PUBLIC_IP__": public_ip,
    "__INJECT_API_KEY__": inject("DASHSCOPE_API_KEY") or inject("OPENAI_API_KEY"),
    "__INJECT_MINERU_TOKEN__": inject("MINERU_API_TOKEN"),
    "__INJECT_NEO4J_PASSWORD__": inject("NEO4J_PASSWORD"),
    "__INJECT_MINIO_ACCESS_KEY__": inject("MINIO_ACCESS_KEY"),
    "__INJECT_MINIO_SECRET_KEY__": inject("MINIO_SECRET_KEY"),
}
for placeholder, value in mapping.items():
    tpl = tpl.replace(placeholder, value)
(app_dir / ".env").write_text(tpl, encoding="utf-8")
# 密钥文件用完即删，避免明文留在服务器
secrets_path.unlink(missing_ok=True)
print("已写入 .env，并清理临时密钥文件")
PY
chmod 600 "$APP_DIR/.env"

# ---------- 重建向量 ----------
if [[ "$REBUILD" == "yes" ]]; then
  log "重建 Milvus 向量（DashScope text-embedding-v4）..."
  (cd "$APP_DIR" && "$APP_DIR/.venv/bin/python" deploy/rebuild_vectors.py)
fi

# ---------- systemd 服务 ----------
cat > "/etc/systemd/system/${SERVICE_NAME}.service" <<EOF
[Unit]
Description=ZhangGui ZhiKu RAG Services (8010 / 8001 / 9000)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=root
WorkingDirectory=$APP_DIR
Environment=PYTHONUNBUFFERED=1
Environment=PYTHONIOENCODING=utf-8
ExecStart=$APP_DIR/.venv/bin/python $APP_DIR/start_all.py
ExecStop=/bin/kill -TERM \$MAINPID
Restart=always
RestartSec=5
StandardOutput=append:$APP_DIR/logs/service.log
StandardError=append:$APP_DIR/logs/service.log

[Install]
WantedBy=multi-user.target
EOF

start_service
health_check

log "部署完成！"
echo "  导入页:  http://${PUBLIC_IP}:8010/import.html"
echo "  对话页:  http://${PUBLIC_IP}:8001/chat.html"
echo "  文件服务: http://${PUBLIC_IP}:9000/health"
echo "  查看日志: journalctl -u ${SERVICE_NAME} -f"
echo "  安全组需放行 TCP 8010 / 8001 / 9000"
