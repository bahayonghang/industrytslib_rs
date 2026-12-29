#!/usr/bin/env bash
# 临时凭据只存在于容器内存和验证进程的环境，不传命令行或 Docker 配置。
set +x
set -euo pipefail
cd "$(dirname "$0")/.."
image=postgres:17.6-bookworm@sha256:45cd22f8d32e189d245403954882f88e7a8714301fda80dab6da90f1265b25a3

# Git Bash 不应把容器内路径翻译成宿主的盘符。
docker_cmd() { MSYS_NO_PATHCONV=1 command docker "$@"; }
cid=''
cleanup() {
    unset ITS_PG_ADMIN_URL ITS_PG_READER_URL ITS_PG_WRITER_URL
    if [[ -n "$cid" ]]; then
        docker_cmd rm -fv "$cid"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

cid=$(docker_cmd run --detach --rm --publish 127.0.0.1::5432 \
    --tmpfs /run/its --tmpfs /var/lib/postgresql/data \
    --env POSTGRES_PASSWORD_FILE=/run/its/root "$image" bash -euo pipefail -c '
    umask 077
    for role in root admin reader writer; do
        od -An -N32 -tx1 /dev/urandom | tr -d " \n" > "/run/its/$role"
    done
    chown postgres /run/its/root
    exec docker-entrypoint.sh postgres
')

# 初始化阶段的临时服务器只监听 Unix 套接字；等待最终的 TCP 服务。
docker_cmd exec -i "$cid" bash -euo pipefail <<'BOOTSTRAP'
timeout 60 bash -c 'until pg_isready -q -h 127.0.0.1 -U postgres; do sleep 1; done'
export admin="$(cat /run/its/admin)" reader="$(cat /run/its/reader)" writer="$(cat /run/its/writer)"
psql -X -q -U postgres -v ON_ERROR_STOP=1 <<'SQL'
\set VERBOSITY terse
\getenv admin admin
\getenv reader reader
\getenv writer writer
CREATE ROLE its_fixture LOGIN PASSWORD :'admin';
CREATE ROLE its_reader LOGIN PASSWORD :'reader';
CREATE ROLE its_writer LOGIN PASSWORD :'writer';
GRANT CREATE ON DATABASE postgres TO its_fixture;
ALTER ROLE its_reader SET default_transaction_read_only = on;
ALTER ROLE its_writer SET lock_timeout = '300ms';
ALTER DATABASE postgres SET statement_timeout = '5s';
SQL
BOOTSTRAP

endpoint=$(docker_cmd port "$cid" 5432/tcp)
endpoint=${endpoint%$'\r'}
[[ "$endpoint" =~ ^127\.0\.0\.1:[0-9]+$ ]]
ITS_PG_ADMIN_URL="postgres://its_fixture:$(docker_cmd exec "$cid" cat /run/its/admin)@$endpoint/postgres?sslmode=disable"
ITS_PG_READER_URL="postgres://its_reader:$(docker_cmd exec "$cid" cat /run/its/reader)@$endpoint/postgres?sslmode=disable"
ITS_PG_WRITER_URL="postgres://its_writer:$(docker_cmd exec "$cid" cat /run/its/writer)@$endpoint/postgres?sslmode=disable"
export ITS_PG_ADMIN_URL ITS_PG_READER_URL ITS_PG_WRITER_URL
if (( $# )); then
    ITS_PG_CONTAINER="$cid" "$@"
else
    cargo test --locked -p its-data --no-default-features --features files,postgres --test sql -- postgres:: --ignored
fi
