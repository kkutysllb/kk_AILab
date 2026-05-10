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
# 如果被本项目进程占用则复用，被其他项目占用则告警跳过
check_port_available() {
    local port="$1"
    local name="$2"
    local pid_file="$3"
    
    if ! lsof -Pi :"$port" -sTCP:LISTEN -t >/dev/null 2>&1; then
        # 端口空闲，可以启动
        return 0
    fi
    
    # 端口被占用，检查是否是本项目进程
    if pid=$(is_process_running "$pid_file"); then
        warn "$name 端口 $port 已被本项目占用 (PID: $pid)，复用现有进程"
        return 2  # 本项目进程占用，复用
    fi
    
    # 端口被其他项目占用，只告警不杀进程
    local occupying_pids
    occupying_pids=$(lsof -Pi :"$port" -sTCP:LISTEN -t 2>/dev/null || true)
    error "$name 端口 $port 已被其他进程占用 (PID: $occupying_pids)，跳过启动"
    error "如需释放端口，请手动处理: lsof -Pi :$port -sTCP:LISTEN"
    return 1  # 其他项目占用，跳过
}

# 启动 Redis
start_redis() {
    info "检查 Redis 状态..."
    if redis-cli ping &>/dev/null; then
        log "Redis 已在运行"
        return 0
    fi
    
    info "启动 Redis..."
    redis-server --daemonize no --loglevel warning > "$LOG_DIR/redis.log" 2>&1 &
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

# 启动后端（mode: dev 开发模式含热重载, prod 生产模式）
start_backend() {
    local mode="${1:-dev}"

    if is_process_running "$PID_DIR/backend.pid"; then
        warn "后端已在运行 (PID: $(cat "$PID_DIR/backend.pid"))"
        return 0
    fi

    # 检查端口是否被其他项目占用
    check_port_available "8897" "后端" "$PID_DIR/backend.pid"
    local port_check=$?
    if [ $port_check -eq 1 ]; then
        return 1  # 被其他项目占用，跳过
    fi
    if [ $port_check -eq 2 ]; then
        return 0  # 被本项目占用，复用
    fi

    local reload_flag="--reload"
    local mode_label="开发模式"
    if [ "$mode" = "prod" ]; then
        reload_flag=""
        mode_label="生产模式"
    fi

    info "启动后端 API (${mode_label}, port 8897)..."
    cd "$ROOT_DIR/backend"

    # 启动后端
    nohup uvicorn app.main:app $reload_flag --port 8897 --host 0.0.0.0 > "$LOG_DIR/backend.log" 2>&1 &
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
    
    nohup arq app.tasks.worker.WorkerSettings > "$LOG_DIR/worker.log" 2>&1 &
    local worker_pid=$!
    echo "$worker_pid" > "$PID_DIR/worker.pid"
    sleep 2
    
    log "ARQ Worker 已启动 (PID: $worker_pid)"
}

# 启动前端（mode: dev 开发服务器, prod 构建产物预览）
start_frontend() {
    local mode="${1:-dev}"

    if is_process_running "$PID_DIR/frontend.pid"; then
        warn "前端已在运行 (PID: $(cat "$PID_DIR/frontend.pid"))"
        return 0
    fi
    
    # 检查端口是否被其他项目占用
    check_port_available "5173" "前端" "$PID_DIR/frontend.pid"
    local port_check=$?
    if [ $port_check -eq 1 ]; then
        return 1  # 被其他项目占用，跳过
    fi
    if [ $port_check -eq 2 ]; then
        return 0  # 被本项目占用，复用
    fi
    
    cd "$ROOT_DIR/frontend"
    
    if [ "$mode" = "prod" ]; then
        # 生产模式：先构建，再用 vite preview 启动
        info "构建前端 (Vite)..."
        npm run build || { error "前端构建失败"; return 1; }
        log "前端构建完成"
        info "启动前端预览服务器 (port 5173)..."
        nohup npm run preview -- --port 5173 --host 0.0.0.0 > "$LOG_DIR/frontend.log" 2>&1 &
    else
        info "启动前端开发服务器 (port 5173)..."
        nohup npm run dev > "$LOG_DIR/frontend.log" 2>&1 &
    fi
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

# 启动 OpenMAIC（mode: dev 开发模式, prod 生产模式）
start_openmaic() {
    local mode="${1:-dev}"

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
    
    # 检查端口是否被其他项目占用
    check_port_available "3742" "OpenMAIC" "$PID_DIR/openmaic.pid"
    local port_check=$?
    if [ $port_check -eq 1 ]; then
        return 1  # 被其他项目占用，跳过
    fi
    if [ $port_check -eq 2 ]; then
        return 0  # 被本项目占用，复用
    fi
    
    cd "$ROOT_DIR/OpenMAIC"
    
    if [ "$mode" = "prod" ]; then
        # 生产模式：先构建，再用 next start 启动
        info "构建 OpenMAIC (Next.js)..."
        pnpm build || { error "OpenMAIC 构建失败"; return 1; }
        log "OpenMAIC 构建完成"
        info "启动 OpenMAIC 生产服务器 (port 3742)..."
        nohup pnpm exec next start -p 3742 > "$LOG_DIR/openmaic.log" 2>&1 &
    else
        info "启动 OpenMAIC 开发服务器 (port 3742)..."
        nohup pnpm exec next dev -p 3742 > "$LOG_DIR/openmaic.log" 2>&1 &
    fi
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
# 仅停止本项目启动的进程，不影响其他项目
stop_process() {
    local name="$1"
    local pid_file="$2"
    local port="${3:-}"
    
    if pid=$(is_process_running "$pid_file"); then
        # 在 kill 之前提前采集 PGID，避免进程死后无法查询
        local pgid
        pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ' || true)
        
        info "停止 $name (PID: $pid)..."
        kill "$pid" 2>/dev/null || true
        
        # 等待进程退出
        for i in {1..10}; do
            if ! kill -0 "$pid" 2>/dev/null; then
                log "$name 已停止"
                rm -f "$pid_file"
                # 清理端口残留子进程（pnpm/next 子进程可能不会被父进程 kill 链式终止）
                # 传递 PGID，只杀同进程组的子进程
                if [ -n "$port" ]; then
                    kill_port "$port" "$name" "$pgid"
                fi
                return 0
            fi
            sleep 0.5
        done
        
        # 强制终止
        warn "$name 未响应，强制终止..."
        kill -9 "$pid" 2>/dev/null || true
        rm -f "$pid_file"
        # 清理端口残留子进程
        if [ -n "$port" ]; then
            kill_port "$port" "$name" "$pgid"
        fi
        log "$name 已强制停止"
    else
        log "$name 未运行"
        # PID 文件不存在，无法确认端口上的进程是否属于本项目
        # 为避免误杀其他项目，仅告警提示用户手动处理
        if [ -n "$port" ]; then
            local pids
            pids=$(lsof -Pi :"$port" -sTCP:LISTEN -t 2>/dev/null || true)
            if [ -n "$pids" ]; then
                warn "$name 端口 $port 仍有进程占用 (PID: $pids)，无法确认是否属于本项目，未自动清理"
                warn "如需清理，请手动处理: lsof -Pi :$port -sTCP:LISTEN"
            fi
        fi
    fi
}

# 清理占用指定端口的本项目残留子进程
# 通过 PGID 精确过滤，只杀属于本项目进程组的子进程，不影响其他项目
kill_port() {
    local port="$1"
    local name="$2"
    local pgid="${3:-}"  # 可选：进程组 PGID，用于过滤
    local pids
    pids=$(lsof -Pi :"$port" -sTCP:LISTEN -t 2>/dev/null || true)
    if [ -z "$pids" ]; then
        return 0  # 端口无进程，无需清理
    fi
    
    # 必须有 PGID 才能安全过滤，避免误杀其他项目进程
    if [ -z "$pgid" ]; then
        warn "$name 端口 $port 有进程占用 (PID: $pids)，但无 PGID 信息，跳过自动清理以免影响其他项目"
        return 0
    fi
    
    # 只杀属于同一进程组的子进程
    local pids_to_kill=""
    for pid in $pids; do
        local pid_pgid
        pid_pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ' || true)
        if [ "$pid_pgid" = "$pgid" ]; then
            pids_to_kill="$pids_to_kill $pid"
        fi
    done
    
    if [ -n "$pids_to_kill" ]; then
        info "清理 $name 端口 $port 残留子进程:$pids_to_kill"
        echo $pids_to_kill | xargs kill -9 2>/dev/null || true
        sleep 0.5
        # 验证端口是否已释放
        if lsof -Pi :"$port" -sTCP:LISTEN -t >/dev/null 2>&1; then
            local remaining
            remaining=$(lsof -Pi :"$port" -sTCP:LISTEN -t 2>/dev/null || true)
            warn "端口 $port 仍有进程占用 (PID: $remaining)，可能属于其他项目"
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
    local mode="dev"

    # 解析参数
    while [ $# -gt 0 ]; do
        case "$1" in
            --prod) mode="prod"; shift ;;
            *) shift ;;
        esac
    done

    if [ "$mode" = "prod" ]; then
        log "启动 AILab 所有服务（生产模式）..."
    else
        log "启动 AILab 所有服务（开发模式）..."
    fi
    echo ""
    
    # 激活 conda
    activate_conda
    
    # 启动 Redis
    start_redis || exit 1
    echo ""
    
    # 启动后端
    start_backend "$mode" || exit 1
    echo ""
    
    # 启动 Worker
    start_worker
    echo ""
    
    # 启动前端
    start_frontend "$mode"
    echo ""
    
    # 启动 OpenMAIC
    start_openmaic "$mode"
    echo ""
    
    # 显示状态
    cmd_status
}

cmd_stop() {
    local stop_redis=false
    
    # 解析参数
    while [ $# -gt 0 ]; do
        case "$1" in
            --with-redis)
                stop_redis=true
                shift
                ;;
            *)
                shift
                ;;
        esac
    done
    
    log "停止 AILab 所有服务..."
    echo ""
    
    stop_process "前端" "$PID_DIR/frontend.pid" "5173"
    stop_process "OpenMAIC" "$PID_DIR/openmaic.pid" "3742"
    stop_process "ARQ Worker" "$PID_DIR/worker.pid"
    stop_process "后端" "$PID_DIR/backend.pid" "8897"
    
    # Redis 默认不停止（可能是系统服务或被其他项目共用）
    if [ "$stop_redis" = true ]; then
        if [ -f "$PID_DIR/redis.pid" ]; then
            if pid=$(is_process_running "$PID_DIR/redis.pid"); then
                info "停止 Redis (PID: $pid)..."
                kill "$pid" 2>/dev/null || true
                rm -f "$PID_DIR/redis.pid"
                log "Redis 已停止"
            fi
        fi
    else
        if [ -f "$PID_DIR/redis.pid" ]; then
            info "Redis 默认不停止（可能被其他项目共用），如需停止请使用: ./start.sh stop --with-redis"
        fi
    fi
    
    echo ""
    log "所有服务已停止"
}

cmd_restart() {
    log "重启 AILab 所有服务..."
    echo ""
    cmd_stop "$@"
    echo ""
    sleep 1
    cmd_start "$@"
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

cmd_build() {
    log "构建前端项目..."
    echo ""
    
    # ── 构建 AILab 前端 ──
    if [ -d "$ROOT_DIR/frontend" ]; then
        info "构建 AILab 前端 (Vite)..."
        cd "$ROOT_DIR/frontend"
        npm run build || {
            error "AILab 前端构建失败"
            return 1
        }
        log "AILab 前端构建完成 → frontend/dist/"
    else
        warn "AILab 前端目录不存在，跳过"
    fi
    echo ""
    
    # ── 构建 OpenMAIC 前端 ──
    if [ -d "$ROOT_DIR/OpenMAIC" ]; then
        info "构建 OpenMAIC 前端 (Next.js)..."
        cd "$ROOT_DIR/OpenMAIC"
        pnpm build || {
            error "OpenMAIC 前端构建失败"
            return 1
        }
        log "OpenMAIC 前端构建完成 → OpenMAIC/.next/"
    else
        warn "OpenMAIC 目录不存在，跳过"
    fi
    
    echo ""
    log "所有前端构建完成"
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
    echo "║    start       启动所有服务（开发模式，默认）                ║"
    echo "║    stop        停止所有服务（不含Redis）                      ║"
    echo "║    restart     重启所有服务                                  ║"
    echo "║    status      查看服务状态                                  ║"
    echo "║    logs [服务]  查看日志 (backend|frontend|worker|redis|openmaic|all) ║"
    echo "║    build       构建前端项目 (AILab + OpenMAIC)              ║"
    echo "║    clean       清理临时文件                                  ║"
    echo "║    help        显示此帮助信息                                ║"
    echo "║                                                              ║"
    echo "║  示例:                                                       ║"
    echo "║    ./start.sh                  # 开发模式启动所有服务        ║"
    echo "║    ./start.sh start            # 开发模式启动所有服务        ║"
    echo "║    ./start.sh start --prod     # 生产模式（构建后启动）      ║"
    echo "║    ./start.sh stop --with-redis  # 停止服务并停止Redis       ║"
    echo "║    ./start.sh restart          # 重启所有服务                ║"
    echo "║    ./start.sh restart --prod   # 生产模式重启所有服务        ║"
    echo "║    ./start.sh status           # 查看服务状态                ║"
    echo "║    ./start.sh logs backend     # 查看后端日志                ║"
    echo "║    ./start.sh logs openmaic    # 查看 OpenMAIC 日志          ║"
    echo "║    ./start.sh logs all         # 查看所有日志                ║"
    echo "║    ./start.sh build           # 构建所有前端项目             ║"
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
        shift
        cmd_start "$@"
        ;;
    stop)
        shift  # 移除 'stop'
        cmd_stop "$@"
        ;;
    restart)
        shift
        cmd_restart "$@"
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
    build)
        cmd_build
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
