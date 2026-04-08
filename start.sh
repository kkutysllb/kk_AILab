#!/bin/bash

set -e

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
CONDA_ENV="kk_AILab"
PID_DIR="$ROOT_DIR/.pids"
LOG_DIR="$ROOT_DIR/logs"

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

# 确保目录存在
mkdir -p "$PID_DIR" "$LOG_DIR"

# ─────────────────────────────────────────────────────────────────────────────
# 辅助函数
# ─────────────────────────────────────────────────────────────────────────────

# 获取 conda 环境
activate_conda() {
    info "激活 conda 环境 '$CONDA_ENV'..."
    CONDA_BASE=$(conda info --base 2>/dev/null)
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
    log "conda 环境 '$CONDA_ENV' 已激活"
}

# 检查进程是否在运行
is_process_running() {
    local pid_file="$1"
    if [ -f "$pid_file" ]; then
        local pid=$(cat "$pid_file")
        if kill -0 "$pid" 2>/dev/null; then
            echo "$pid"
            return 0
        fi
    fi
    return 1
}

# 启动 Redis
start_redis() {
    info "检查 Redis 状态..."
    if redis-cli ping &>/dev/null; then
        log "Redis 已在运行"
        return 0
    fi
    
    info "启动 Redis..."
    redis-server --daemonize no --loglevel warning >> "$LOG_DIR/redis.log" 2>&1 &
    local redis_pid=$!
    echo "$redis_pid" > "$PID_DIR/redis.pid"
    
    # 等待 Redis 就绪
    for i in {1..10}; do
        if redis-cli ping &>/dev/null; then
            log "Redis 已启动 (PID: $redis_pid)"
            return 0
        fi
        sleep 0.5
    done
    
    error "Redis 启动失败"
    return 1
}

# 启动后端
start_backend() {
    if is_process_running "$PID_DIR/backend.pid"; then
        warn "后端已在运行 (PID: $(cat "$PID_DIR/backend.pid"))"
        return 0
    fi

    info "启动后端 API (port 8897)..."
    cd "$ROOT_DIR/backend"

    # 检查端口是否被占用
    if lsof -Pi :8897 -sTCP:LISTEN -t >/dev/null 2>&1; then
        warn "端口 8897 已被占用，尝试关闭现有进程..."
        lsof -Pi :8897 -sTCP:LISTEN -t | xargs kill -9 2>/dev/null || true
        sleep 1
    fi

    # 启动后端
    nohup uvicorn app.main:app --reload --port 8897 --host 0.0.0.0 >> "$LOG_DIR/backend.log" 2>&1 &
    local backend_pid=$!
    echo "$backend_pid" > "$PID_DIR/backend.pid"

    # 等待后端就绪
    info "等待后端就绪..."
    for i in {1..30}; do
        if curl -s http://localhost:8897/health >/dev/null 2>&1; then
            log "后端已启动 (PID: $backend_pid)"
            return 0
        fi
        sleep 0.5
    done

    error "后端启动失败，查看日志: tail -f $LOG_DIR/backend.log"
    return 1
}

# 启动 Worker
start_worker() {
    if is_process_running "$PID_DIR/worker.pid"; then
        warn "ARQ Worker 已在运行 (PID: $(cat "$PID_DIR/worker.pid"))"
        return 0
    fi
    
    info "启动 ARQ Worker..."
    cd "$ROOT_DIR/backend"
    
    nohup arq app.tasks.worker.WorkerSettings >> "$LOG_DIR/worker.log" 2>&1 &
    local worker_pid=$!
    echo "$worker_pid" > "$PID_DIR/worker.pid"
    sleep 2
    
    log "ARQ Worker 已启动 (PID: $worker_pid)"
}

# 启动前端
start_frontend() {
    if is_process_running "$PID_DIR/frontend.pid"; then
        warn "前端已在运行 (PID: $(cat "$PID_DIR/frontend.pid"))"
        return 0
    fi
    
    info "启动前端 (port 5173)..."
    cd "$ROOT_DIR/frontend"
    
    # 检查端口是否被占用
    if lsof -Pi :5173 -sTCP:LISTEN -t >/dev/null 2>&1; then
        warn "端口 5173 已被占用，尝试关闭现有进程..."
        lsof -Pi :5173 -sTCP:LISTEN -t | xargs kill -9 2>/dev/null || true
        sleep 1
    fi
    
    # 启动前端
    nohup npm run dev >> "$LOG_DIR/frontend.log" 2>&1 &
    local frontend_pid=$!
    echo "$frontend_pid" > "$PID_DIR/frontend.pid"
    
    # 等待前端就绪
    info "等待前端就绪..."
    for i in {1..30}; do
        if curl -s http://localhost:5173 >/dev/null 2>&1; then
            log "前端已启动 (PID: $frontend_pid)"
            return 0
        fi
        sleep 0.5
    done
    
    warn "前端可能启动较慢，查看日志: tail -f $LOG_DIR/frontend.log"
}

# 启动 OpenMAIC
start_openmaic() {
    if is_process_running "$PID_DIR/openmaic.pid"; then
        warn "OpenMAIC 已在运行 (PID: $(cat "$PID_DIR/openmaic.pid"))"
        return 0
    fi
    
    # 检查 OpenMAIC 目录是否存在
    if [ ! -d "$ROOT_DIR/OpenMAIC" ]; then
        warn "OpenMAIC 目录不存在，跳过启动"
        return 0
    fi
    
    # 检查 .env.local 是否配置
    if [ ! -f "$ROOT_DIR/OpenMAIC/.env.local" ]; then
        warn "OpenMAIC .env.local 未配置，请先配置 MiniMax API Key"
        return 0
    fi
    
    info "启动 OpenMAIC (port 3742)..."
    cd "$ROOT_DIR/OpenMAIC"
    
    # 检查端口是否被占用
    if lsof -Pi :3742 -sTCP:LISTEN -t >/dev/null 2>&1; then
        warn "端口 3742 已被占用，尝试关闭现有进程..."
        lsof -Pi :3742 -sTCP:LISTEN -t | xargs kill -9 2>/dev/null || true
        sleep 1
    fi
    
    # 启动 OpenMAIC (Next.js 开发模式)
    nohup pnpm exec next dev -p 3742 >> "$LOG_DIR/openmaic.log" 2>&1 &
    local openmaic_pid=$!
    echo "$openmaic_pid" > "$PID_DIR/openmaic.pid"
    
    # 等待 OpenMAIC 就绪
    info "等待 OpenMAIC 就绪..."
    for i in {1..40}; do
        if curl -s http://localhost:3742 >/dev/null 2>&1; then
            log "OpenMAIC 已启动 (PID: $openmaic_pid)"
            return 0
        fi
        sleep 0.5
    done
    
    warn "OpenMAIC 可能启动较慢，查看日志: tail -f $LOG_DIR/openmaic.log"
}

# 停止进程（支持可选端口清理）
stop_process() {
    local name="$1"
    local pid_file="$2"
    local port="${3:-}"
    
    if pid=$(is_process_running "$pid_file"); then
        info "停止 $name (PID: $pid)..."
        kill "$pid" 2>/dev/null || true
        
        # 等待进程退出
        for i in {1..10}; do
            if ! kill -0 "$pid" 2>/dev/null; then
                log "$name 已停止"
                rm -f "$pid_file"
                # 清理端口残留进程（pnpm/next 子进程可能不会被父进程 kill 链式终止）
                if [ -n "$port" ]; then
                    kill_port "$port" "$name"
                fi
                return 0
            fi
            sleep 0.5
        done
        
        # 强制终止
        warn "$name 未响应，强制终止..."
        kill -9 "$pid" 2>/dev/null || true
        rm -f "$pid_file"
        # 清理端口残留进程
        if [ -n "$port" ]; then
            kill_port "$port" "$name"
        fi
        log "$name 已强制停止"
    else
        log "$name 未运行"
        # 即使 PID 文件不存在，也尝试清理端口残留
        if [ -n "$port" ]; then
            kill_port "$port" "$name"
        fi
    fi
}

# 清理占用指定端口的进程
kill_port() {
    local port="$1"
    local name="$2"
    local pids
    pids=$(lsof -Pi :"$port" -sTCP:LISTEN -t 2>/dev/null || true)
    if [ -n "$pids" ]; then
        info "清理 $name 端口 $port 残留进程: $pids"
        echo "$pids" | xargs kill -9 2>/dev/null || true
        sleep 0.5
        # 验证端口是否已释放
        if lsof -Pi :"$port" -sTCP:LISTEN -t >/dev/null 2>&1; then
            warn "端口 $port 仍有进程占用"
        else
            log "端口 $port 已释放"
        fi
    fi
}

# 检查服务状态
check_status() {
    local name="$1"
    local pid_file="$2"
    local port="$3"
    
    if pid=$(is_process_running "$pid_file"); then
        local status="${GREEN}运行中${NC}"
        local port_check=""
        if [ -n "$port" ] && curl -s "http://localhost:$port" >/dev/null 2>&1; then
            port_check="${GREEN}✓${NC}"
        elif [ -n "$port" ]; then
            port_check="${YELLOW}启动中${NC}"
        fi
        echo -e "  $name: $status (PID: $pid) $port_check"
    else
        echo -e "  $name: ${RED}已停止${NC}"
        # 清理僵死的 PID 文件
        rm -f "$pid_file"
    fi
}

# ─────────────────────────────────────────────────────────────────────────────
# 命令实现
# ─────────────────────────────────────────────────────────────────────────────

cmd_start() {
    log "启动 AILab 所有服务..."
    echo ""
    
    # 激活 conda
    activate_conda
    
    # 启动 Redis
    start_redis || exit 1
    echo ""
    
    # 启动后端
    start_backend || exit 1
    echo ""
    
    # 启动 Worker
    start_worker
    echo ""
    
    # 启动前端
    start_frontend
    echo ""
    
    # 启动 OpenMAIC
    start_openmaic
    echo ""
    
    # 显示状态
    cmd_status
}

cmd_stop() {
    log "停止 AILab 所有服务..."
    echo ""
    
    stop_process "前端" "$PID_DIR/frontend.pid" "5173"
    stop_process "OpenMAIC" "$PID_DIR/openmaic.pid" "3742"
    stop_process "ARQ Worker" "$PID_DIR/worker.pid"
    stop_process "后端" "$PID_DIR/backend.pid" "8897"
    
    # Redis 不停止（可能是系统服务）
    if [ -f "$PID_DIR/redis.pid" ]; then
        if pid=$(is_process_running "$PID_DIR/redis.pid"); then
            info "停止 Redis (PID: $pid)..."
            kill "$pid" 2>/dev/null || true
            rm -f "$PID_DIR/redis.pid"
            log "Redis 已停止"
        fi
    fi
    
    echo ""
    log "所有服务已停止"
}

cmd_restart() {
    log "重启 AILab 所有服务..."
    echo ""
    cmd_stop
    echo ""
    sleep 1
    cmd_start
}

cmd_status() {
    log "AILab 服务状态:"
    echo ""
    
    # Redis
    if redis-cli ping &>/dev/null; then
        echo -e "  Redis: ${GREEN}运行中${NC} ${GREEN}✓${NC}"
    else
        echo -e "  Redis: ${RED}已停止${NC}"
    fi
    
    # 后端
    check_status "后端 API" "$PID_DIR/backend.pid" "8897"
    
    # Worker
    check_status "ARQ Worker" "$PID_DIR/worker.pid" ""
    
    # 前端
    check_status "前端" "$PID_DIR/frontend.pid" "5173"
    
    # OpenMAIC
    check_status "OpenMAIC" "$PID_DIR/openmaic.pid" "3742"
    
    echo ""
    
    # 访问地址
    if curl -s http://localhost:5173 >/dev/null 2>&1; then
        echo -e "  📱 前端界面: ${CYAN}http://localhost:5173${NC}"
    fi
    if curl -s http://localhost:8897/health >/dev/null 2>&1; then
        echo -e "  🔌 后端 API: ${CYAN}http://localhost:8897${NC}"
        echo -e "  📖 API 文档: ${CYAN}http://localhost:8897/docs${NC}"
    fi
    if curl -s http://localhost:3742 >/dev/null 2>&1; then
        echo -e "  🎓 OpenMAIC: ${CYAN}http://localhost:3742${NC}"
    fi
    
    echo ""
}

cmd_logs() {
    local service="${1:-all}"
    
    case "$service" in
        backend)
            tail -f "$LOG_DIR/backend.log"
            ;;
        frontend)
            tail -f "$LOG_DIR/frontend.log"
            ;;
        worker)
            tail -f "$LOG_DIR/worker.log"
            ;;
        redis)
            tail -f "$LOG_DIR/redis.log"
            ;;
        openmaic)
            tail -f "$LOG_DIR/openmaic.log"
            ;;
        all)
            echo -e "${CYAN}查看所有日志 (Ctrl+C 退出)${NC}"
            echo -e "${CYAN}========================================${NC}"
            echo ""
            tail -f "$LOG_DIR/backend.log" "$LOG_DIR/frontend.log" "$LOG_DIR/worker.log" "$LOG_DIR/openmaic.log" 2>/dev/null
            ;;
        *)
            error "未知服务: $service"
            echo "可用服务: backend, frontend, worker, redis, openmaic, all"
            exit 1
            ;;
    esac
}

cmd_clean() {
    log "清理临时文件..."
    
    # 清理僵死的 PID 文件
    for pid_file in "$PID_DIR"/*.pid; do
        if [ -f "$pid_file" ]; then
            local pid=$(cat "$pid_file")
            if ! kill -0 "$pid" 2>/dev/null; then
                rm -f "$pid_file"
                info "清理无效 PID 文件: $pid_file"
            fi
        fi
    done
    
    # 清理旧日志（保留最近 7 天）
    if command -v find >/dev/null 2>&1; then
        find "$LOG_DIR" -name "*.log" -mtime +7 -delete 2>/dev/null || true
    fi
    
    log "清理完成"
}

show_usage() {
    echo ""
    echo "╔══════════════════════════════════════════════════════════════╗"
    echo "║              🚀 AILab 服务管理脚本                          ║"
    echo "╠══════════════════════════════════════════════════════════════╣"
    echo "║                                                              ║"
    echo "║  用法: ./start.sh <命令>                                     ║"
    echo "║                                                              ║"
    echo "║  命令:                                                       ║"
    echo "║    start       启动所有服务（默认）                          ║"
    echo "║    stop        停止所有服务                                  ║"
    echo "║    restart     重启所有服务                                  ║"
    echo "║    status      查看服务状态                                  ║"
    echo "║    logs [服务]  查看日志 (backend|frontend|worker|redis|openmaic|all) ║"
    echo "║    clean       清理临时文件                                  ║"
    echo "║    help        显示此帮助信息                                ║"
    echo "║                                                              ║"
    echo "║  示例:                                                       ║"
    echo "║    ./start.sh                  # 启动所有服务                ║"
    echo "║    ./start.sh start            # 启动所有服务                ║"
    echo "║    ./start.sh stop             # 停止所有服务                ║"
    echo "║    ./start.sh restart          # 重启所有服务                ║"
    echo "║    ./start.sh status           # 查看服务状态                ║"
    echo "║    ./start.sh logs backend     # 查看后端日志                ║"
    echo "║    ./start.sh logs openmaic    # 查看 OpenMAIC 日志          ║"
    echo "║    ./start.sh logs all         # 查看所有日志                ║"
    echo "║    ./start.sh clean            # 清理临时文件                ║"
    echo "║                                                              ║"
    echo "╚══════════════════════════════════════════════════════════════╝"
    echo ""
}

# ─────────────────────────────────────────────────────────────────────────────
# 主程序
# ─────────────────────────────────────────────────────────────────────────────

COMMAND="${1:-start}"

case "$COMMAND" in
    start)
        cmd_start
        ;;
    stop)
        cmd_stop
        ;;
    restart)
        cmd_restart
        ;;
    status)
        cmd_status
        ;;
    logs)
        cmd_logs "$2"
        ;;
    clean)
        cmd_clean
        ;;
    help|--help|-h)
        show_usage
        ;;
    *)
        error "未知命令: $COMMAND"
        show_usage
        exit 1
        ;;
esac
