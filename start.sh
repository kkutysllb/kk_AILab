#!/bin/bash

set -e

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
CONDA_ENV="kk_AILab"

# 颜色输出
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
MAGENTA='\033[0;35m'
RED='\033[0;31m'
NC='\033[0m'

# 日志函数
log() { echo -e "${GREEN}[AILab]${NC} $1"; }
info() { echo -e "${BLUE}[INFO]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
error() { echo -e "${RED}[ERROR]${NC} $1"; }
service_log() { echo -e "${CYAN}[$1]${NC} $2"; }

# 进程ID存储
REDIS_PID=""
BACKEND_PID=""
WORKER_PID=""
FRONTEND_PID=""

# 清理函数
cleanup() {
    log "正在关闭所有服务..."
    
    # 停止前端
    if [ -n "$FRONTEND_PID" ] && kill -0 $FRONTEND_PID 2>/dev/null; then
        info "停止前端 (PID: $FRONTEND_PID)..."
        kill $FRONTEND_PID 2>/dev/null
        wait $FRONTEND_PID 2>/dev/null
    fi
    
    # 停止 ARQ Worker
    if [ -n "$WORKER_PID" ] && kill -0 $WORKER_PID 2>/dev/null; then
        info "停止 ARQ Worker (PID: $WORKER_PID)..."
        kill $WORKER_PID 2>/dev/null
        wait $WORKER_PID 2>/dev/null
    fi
    
    # 停止后端
    if [ -n "$BACKEND_PID" ] && kill -0 $BACKEND_PID 2>/dev/null; then
        info "停止后端 (PID: $BACKEND_PID)..."
        kill $BACKEND_PID 2>/dev/null
        wait $BACKEND_PID 2>/dev/null
    fi
    
    # 停止 Redis（如果是脚本启动的）
    if [ -n "$REDIS_PID" ] && kill -0 $REDIS_PID 2>/dev/null; then
        info "停止 Redis (PID: $REDIS_PID)..."
        kill $REDIS_PID 2>/dev/null
        wait $REDIS_PID 2>/dev/null
    fi
    
    log "所有服务已停止"
    exit 0
}

# 设置信号捕获
trap cleanup EXIT INT TERM

# 激活 conda 环境
info "激活 conda 环境 '$CONDA_ENV'..."
CONDA_BASE=$(conda info --base 2>/dev/null)
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
log "conda 环境 '$CONDA_ENV' 已激活"

# ─────────────────────────────────────────────────────────────────────────────
# 1. 启动 Redis
# ─────────────────────────────────────────────────────────────────────────────

info "检查 Redis 状态..."
if redis-cli ping &>/dev/null; then
    log "Redis 已在运行"
else
    info "启动 Redis..."
    redis-server --daemonize no --loglevel warning 2>&1 | sed "s/^/${MAGENTA}[redis]${NC} /" &
    REDIS_PID=$!
    
    # 等待 Redis 就绪
    for i in {1..10}; do
        if redis-cli ping &>/dev/null; then
            log "Redis 已启动 (PID: $REDIS_PID)"
            break
        fi
        sleep 0.5
    done
    
    if ! redis-cli ping &>/dev/null; then
        error "Redis 启动失败"
        exit 1
    fi
fi

# ─────────────────────────────────────────────────────────────────────────────
# 2. 启动后端 API
# ─────────────────────────────────────────────────────────────────────────────

info "启动后端 API (port 8897)..."
cd "$ROOT_DIR/backend"

# 检查端口是否被占用
if lsof -Pi :8897 -sTCP:LISTEN -t >/dev/null 2>&1; then
    warn "端口 8897 已被占用，尝试关闭现有进程..."
    lsof -Pi :8897 -sTCP:LISTEN -t | xargs kill -9 2>/dev/null || true
    sleep 1
fi

# 确保 logs 目录存在
mkdir -p "$ROOT_DIR/logs"

# 启动时清空日志文件
> "$ROOT_DIR/logs/backend.log"
> "$ROOT_DIR/logs/frontend.log"

# 后端日志同时写入文件和控制台
uvicorn app.main:app --reload --port 8897 --host 0.0.0.0 2>&1 | tee "$ROOT_DIR/logs/backend.log" &
BACKEND_PID=$!

# 等待后端就绪
info "等待后端就绪..."
for i in {1..30}; do
    if curl -s http://localhost:8897/health >/dev/null 2>&1; then
        log "后端已启动 (PID: $BACKEND_PID)"
        break
    fi
    sleep 0.5
done

if ! curl -s http://localhost:8897/health >/dev/null 2>&1; then
    error "后端启动失败"
    exit 1
fi

# ─────────────────────────────────────────────────────────────────────────────
# 3. 启动 ARQ Worker
# ─────────────────────────────────────────────────────────────────────────────

info "启动 ARQ Worker..."
cd "$ROOT_DIR/backend"

# 检查是否已有 worker 在运行
if pgrep -f "arq app.tasks.worker.WorkerSettings" >/dev/null 2>&1; then
    warn "ARQ Worker 已在运行，跳过启动"
else
    arq app.tasks.worker.WorkerSettings 2>&1 | sed "s/^/${MAGENTA}[worker]${NC} /" &
    WORKER_PID=$!
    sleep 2
    log "ARQ Worker 已启动 (PID: $WORKER_PID)"
fi

# ─────────────────────────────────────────────────────────────────────────────
# 4. 启动前端
# ─────────────────────────────────────────────────────────────────────────────

info "启动前端 (port 5173)..."
cd "$ROOT_DIR/frontend"

# 检查端口是否被占用
if lsof -Pi :5173 -sTCP:LISTEN -t >/dev/null 2>&1; then
    warn "端口 5173 已被占用，尝试关闭现有进程..."
    lsof -Pi :5173 -sTCP:LISTEN -t | xargs kill -9 2>/dev/null || true
    sleep 1
fi

npm run dev 2>&1 | tee "$ROOT_DIR/logs/frontend.log" &
FRONTEND_PID=$!

# 等待前端就绪
info "等待前端就绪..."
for i in {1..30}; do
    if curl -s http://localhost:5173 >/dev/null 2>&1; then
        log "前端已启动 (PID: $FRONTEND_PID)"
        break
    fi
    sleep 0.5
done

# ─────────────────────────────────────────────────────────────────────────────
# 服务状态汇总
# ─────────────────────────────────────────────────────────────────────────────

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║                   🚀 AILab 服务已启动                        ║"
echo "╠══════════════════════════════════════════════════════════════╣"
echo "║  📱 前端界面: http://localhost:5173                          ║"
echo "║  🔌 后端 API: http://localhost:8897                         ║"
echo "║  📖 API 文档: http://localhost:8897/docs                    ║"
echo "║  🔧 健康检查: http://localhost:8897/health                  ║"
echo "╠══════════════════════════════════════════════════════════════╣"
echo "║  服务进程:                                                   ║"
[ -n "$REDIS_PID" ] && echo "║    • Redis      (PID: $REDIS_PID)" || echo "║    • Redis      (已存在)"
echo "║    • Backend    (PID: $BACKEND_PID)"
[ -n "$WORKER_PID" ] && echo "║    • Worker     (PID: $WORKER_PID)" || echo "║    • Worker     (已存在)"
echo "║    • Frontend   (PID: $FRONTEND_PID)"
echo "╠══════════════════════════════════════════════════════════════╣"
echo "║  按 Ctrl+C 停止所有服务                                      ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# 保持脚本运行，等待用户中断
wait $FRONTEND_PID
