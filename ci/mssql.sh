#!/usr/bin/env bash
# 临时凭据与自签 TLS 证书仅存于容器 tmpfs 与验证进程环境，不传命令行或 Docker 配置。
set +x
set -euo pipefail
cd "$(dirname "$0")/.."
image='mcr.microsoft.com/mssql/server:2022-latest@sha256:aa8b3d8c1fcfbc2613c30c9f47df4cdb83cca7d1af3793809be23d9268dc8aff'

docker_cmd() { MSYS_NO_PATHCONV=1 command docker "$@"; }
cid=''
cert_dir=''
cleanup() {
    local status=$?
    if [[ -n "$cid" ]]; then
        if (( status != 0 )); then
            echo "=== mssql container state ===" >&2
            docker_cmd inspect -f 'status={{.State.Status}} exit={{.State.ExitCode}} oom={{.State.OOMKilled}} error={{.State.Error}}' "$cid" >&2 || true
            echo "=== mssql container logs (redacted) ===" >&2
            docker_cmd logs --tail 80 "$cid" 2>&1 | sed -E 's/Its![0-9a-f]{32}9a/<redacted>/g; s/(PASSWORD|Password|password|PW|pw|secret|SECRET)=[^ ;"]+/\1=<redacted>/g' >&2 || true
        fi
        docker_cmd rm -fv "$cid" >/dev/null 2>&1 || true
    fi
    unset MSSQL_SA_PASSWORD ITS_MSSQL_PORT \
        ITS_MSSQL_ADMIN_USER ITS_MSSQL_ADMIN_PASSWORD \
        ITS_MSSQL_READER_USER ITS_MSSQL_READER_PASSWORD \
        ITS_MSSQL_WRITER_USER ITS_MSSQL_WRITER_PASSWORD \
        ITS_MSSQL_CERT_PATH ITS_MSSQL_WRONG_CERT_PATH
    if [[ -n "$cert_dir" && -d "$cert_dir" ]]; then
        rm -rf "$cert_dir"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

ensure_running() {
    local running
    running=$(docker_cmd inspect -f '{{.State.Running}}' "$cid" 2>/dev/null | tr -d '\r' || true)
    if [[ "$running" != "true" ]]; then
        echo "SQL Server 容器已提前退出" >&2
        return 1
    fi
}

# 在宿主临时目录生成临时自签证书；私钥经 stdin 写入容器 tmpfs 后立即删除宿主副本。
cert_dir=$(mktemp -d)
chmod 700 "$cert_dir"
openssl req -x509 -nodes -newkey rsa:2048 -days 2 \
    -subj "/CN=127.0.0.1" \
    -addext "subjectAltName=IP:127.0.0.1,DNS:localhost" \
    -keyout "$cert_dir/server.key" -out "$cert_dir/server.crt" >/dev/null 2>&1
chmod 600 "$cert_dir/server.key"
chmod 644 "$cert_dir/server.crt"
openssl req -x509 -nodes -newkey rsa:2048 -days 2 \
    -subj "/CN=127.0.0.1" \
    -addext "subjectAltName=IP:127.0.0.1,DNS:localhost" \
    -keyout "$cert_dir/wrong.key" -out "$cert_dir/wrong.crt" >/dev/null 2>&1
rm -f "$cert_dir/wrong.key"

rand_pw() {
    printf 'Its!%s9a' "$(openssl rand -hex 16 | tr -d '\r')"
}
MSSQL_SA_PASSWORD=$(rand_pw)
ITS_MSSQL_ADMIN_PASSWORD=$(rand_pw)
ITS_MSSQL_READER_PASSWORD=$(rand_pw)
ITS_MSSQL_WRITER_PASSWORD=$(rand_pw)
export MSSQL_SA_PASSWORD

cid=$(docker_cmd run --detach --publish 127.0.0.1::1433 \
    --tmpfs /run/its:mode=0700,uid=10001,gid=0,size=16m \
    --tmpfs /var/opt/mssql:uid=10001,gid=0,mode=0770,size=1536m \
    --env ACCEPT_EULA=Y \
    --env MSSQL_PID=Developer \
    --env MSSQL_MEMORY_LIMIT_MB=2048 \
    --env MSSQL_SA_PASSWORD \
    --env MSSQL_FORCE_ENCRYPTION=1 \
    --user 10001:0 \
    "$image" bash -euo pipefail -c '
    echo "[its-mssql] waiting for TLS assets" >&2
    for _ in $(seq 1 150); do
        [[ -f /run/its/ready ]] && break
        sleep 0.2
    done
    test -f /run/its/ready
    rm -f /run/its/ready
    echo "[its-mssql] exec sqlservr" >&2
    exec /opt/mssql/bin/sqlservr
')

ensure_running
# 私钥、证书与配置均通过 stdin 以 uid 10001:0 直接写入容器，不经环境变量、命令行或宿主永久卷。
docker_cmd exec -i "$cid" bash -euo pipefail -c 'umask 077; cat > /run/its/server.key' < "$cert_dir/server.key"
rm -f "$cert_dir/server.key"
docker_cmd exec -i "$cid" bash -euo pipefail -c 'umask 022; cat > /run/its/server.crt' < "$cert_dir/server.crt"
docker_cmd exec -u 0:0 -i "$cid" bash -euo pipefail -c '
    mkdir -p /var/opt/mssql/data /var/opt/mssql/log /var/opt/mssql/secrets
    chown -R 10001:0 /var/opt/mssql
    chmod 0770 /var/opt/mssql /var/opt/mssql/data /var/opt/mssql/log /var/opt/mssql/secrets
    ls -ld /run/its /var/opt/mssql /var/opt/mssql/data >&2
'
docker_cmd exec -i "$cid" bash -euo pipefail -c '
    umask 022
    cat > /var/opt/mssql/mssql.conf <<EOF
[network]
tlscert = /run/its/server.crt
tlskey = /run/its/server.key
tlsprotocols = 1.2
forceencryption = 1
EOF
    chmod 0644 /var/opt/mssql/mssql.conf
    test -s /run/its/server.key
    test -s /run/its/server.crt
    test -s /var/opt/mssql/mssql.conf
    touch /run/its/ready
'

# 通过容器内环境变量传入初始化密码，避免出现在命令行或日志。
ready=0
for _ in $(seq 1 90); do
    ensure_running
    if docker_cmd exec -i -e SQLCMDPASSWORD="$MSSQL_SA_PASSWORD" "$cid" bash -euo pipefail -c '
        sqlcmd_bin=/opt/mssql-tools18/bin/sqlcmd
        [[ -x "$sqlcmd_bin" ]] || sqlcmd_bin=/opt/mssql-tools/bin/sqlcmd
        "$sqlcmd_bin" -S 127.0.0.1 -U sa -C -l 2 -Q "SELECT 1" >/dev/null 2>&1
    '; then
        ready=1
        break
    fi
    sleep 1
done
(( ready == 1 )) || { echo 'SQL Server 容器未在 90 秒内就绪' >&2; exit 1; }

docker_cmd exec -i \
    -e SQLCMDPASSWORD="$MSSQL_SA_PASSWORD" \
    -e ITS_ADMIN_PW="$ITS_MSSQL_ADMIN_PASSWORD" \
    -e ITS_READER_PW="$ITS_MSSQL_READER_PASSWORD" \
    -e ITS_WRITER_PW="$ITS_MSSQL_WRITER_PASSWORD" \
    "$cid" bash -euo pipefail <<'BOOTSTRAP'
sqlcmd_bin=/opt/mssql-tools18/bin/sqlcmd
if [[ ! -x "$sqlcmd_bin" ]]; then
    sqlcmd_bin=/opt/mssql-tools/bin/sqlcmd
fi
"$sqlcmd_bin" -S 127.0.0.1 -U sa -C -b -v ADMIN_PW="$ITS_ADMIN_PW" READER_PW="$ITS_READER_PW" WRITER_PW="$ITS_WRITER_PW" <<'SQL'
CREATE LOGIN its_fixture WITH PASSWORD = N'$(ADMIN_PW)', CHECK_POLICY = ON;
CREATE LOGIN its_reader WITH PASSWORD = N'$(READER_PW)', CHECK_POLICY = ON;
CREATE LOGIN its_writer WITH PASSWORD = N'$(WRITER_PW)', CHECK_POLICY = ON;
GRANT CREATE ANY DATABASE TO its_fixture;
GRANT VIEW SERVER STATE TO its_fixture;
GRANT ALTER ANY CONNECTION TO its_fixture;
GO
SQL
BOOTSTRAP

unset MSSQL_SA_PASSWORD
endpoint=$(docker_cmd port "$cid" 1433/tcp)
endpoint=${endpoint%$'\r'}
[[ "$endpoint" =~ ^127\.0\.0\.1:([0-9]+)$ ]]
ITS_MSSQL_PORT="${BASH_REMATCH[1]}"
ITS_MSSQL_ADMIN_USER=its_fixture
ITS_MSSQL_READER_USER=its_reader
ITS_MSSQL_WRITER_USER=its_writer
ITS_MSSQL_CERT_PATH="$cert_dir/server.crt"
ITS_MSSQL_WRONG_CERT_PATH="$cert_dir/wrong.crt"
export ITS_MSSQL_PORT \
    ITS_MSSQL_ADMIN_USER ITS_MSSQL_ADMIN_PASSWORD \
    ITS_MSSQL_READER_USER ITS_MSSQL_READER_PASSWORD \
    ITS_MSSQL_WRITER_USER ITS_MSSQL_WRITER_PASSWORD \
    ITS_MSSQL_CERT_PATH ITS_MSSQL_WRONG_CERT_PATH

if (( $# )); then
    ITS_MSSQL_CONTAINER="$cid" "$@"
else
    cargo test --locked -p its-data --no-default-features --features files,mssql --test mssql -- --ignored --test-threads=1
fi
