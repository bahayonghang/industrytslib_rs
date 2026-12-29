#!/usr/bin/env bash
set +x
set -euo pipefail
cd "$(dirname "$0")/.."

v2='influxdb:2.7.12@sha256:7ee90806d2b078a1d70a8ce3f454698997d992427f369ce7f2df11689de80644'
v3='influxdb:3.5.0-core@sha256:28cb716470df458e81cf299ffe6a8f778452b0e648d19d23ba9162a224ed06cf'

# 先编译，避免凭据进入依赖构建脚本的环境。
test_cmd=(cargo test --release --locked --no-default-features -p its-data --features influx --test influx_service)
if (( $# == 0 )); then
    "${test_cmd[@]}" --no-run
fi
network=''
containers=()
cleanup() {
    if ((${#containers[@]})); then
        docker rm -fv "${containers[@]}"
    fi
    if [[ -n $network ]]; then
        docker network rm "$network"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# Git Bash 调用原生 Windows CLI 时，命令替换会保留 CRLF 的 CR。
docker_id() {
    docker "$@" | tr -d '\r'
}
random_hex() {
    openssl rand -hex "$1" | tr -d '\r'
}
network=$(docker_id network create "its-history-$(random_hex 8)")

# 仅通过环境传入临时初始化密钥，不把值放进命令行或输出容器日志。
DOCKER_INFLUXDB_INIT_PASSWORD=$(random_hex 24)
DOCKER_INFLUXDB_INIT_ADMIN_TOKEN=$(random_hex 32)
export DOCKER_INFLUXDB_INIT_PASSWORD DOCKER_INFLUXDB_INIT_ADMIN_TOKEN
id2=$(docker_id run -d --network "$network" -p 127.0.0.1::8086 \
    -e DOCKER_INFLUXDB_INIT_MODE=setup -e DOCKER_INFLUXDB_INIT_USERNAME=operator \
    -e DOCKER_INFLUXDB_INIT_PASSWORD -e DOCKER_INFLUXDB_INIT_ADMIN_TOKEN \
    -e DOCKER_INFLUXDB_INIT_ORG=its -e DOCKER_INFLUXDB_INIT_BUCKET=history "$v2")
containers+=("$id2")
ITS_INFLUX2_TOKEN=$DOCKER_INFLUXDB_INIT_ADMIN_TOKEN
unset DOCKER_INFLUXDB_INIT_PASSWORD DOCKER_INFLUXDB_INIT_ADMIN_TOKEN
id3=$(docker_id run -d --network "$network" -p 127.0.0.1::8181 "$v3" serve \
    --node-id its --object-store memory --disable-authz health,ping)
containers+=("$id3")
ITS_INFLUX2_URL="http://$(docker_id port "$id2" 8086/tcp)"
ITS_INFLUX3_URL="http://$(docker_id port "$id3" 8181/tcp)"
for host in "$ITS_INFLUX2_URL" "$ITS_INFLUX3_URL"; do
    [[ $host == http://127.0.0.1:* ]]
    curl --noproxy '*' -fsS --max-time 3 --retry 60 --retry-delay 1 --retry-all-errors \
        "$host/health" > /dev/null
done
# 只开放健康检查。首次管理员令牌在容器内签发，原始响应不落盘。
ITS_INFLUX3_TOKEN=$(docker exec "$id3" influxdb3 create token --admin 2>&1 | tr -d '\r' |
    awk '{ for (i=1; i<=NF; i++) if ($i ~ /^apiv3_/) tokens[$i]=1 }
         END { for (t in tokens) { print t; n++ } exit (n != 1) }') ||
    { echo '未能在 InfluxDB Core 签发唯一的管理员令牌' >&2; exit 1; }
export ITS_INFLUX2_URL ITS_INFLUX3_URL ITS_INFLUX2_TOKEN ITS_INFLUX3_TOKEN
if (( $# )); then
    export ITS_INFLUX2_CONTAINER="$id2" ITS_INFLUX3_CONTAINER="$id3"
    ITS_INFLUX_PHASE=connected "$@"
else
    "${test_cmd[@]}" -- --ignored --exact influx2_flux_history influx3_sql_history --test-threads=1
fi
docker stop "$id2" "$id3"
if (( $# )); then
    ITS_INFLUX_PHASE=disconnected "$@"
else
    "${test_cmd[@]}" -- --ignored --exact disconnected_read_retries_once_but_never_replays_write
fi
