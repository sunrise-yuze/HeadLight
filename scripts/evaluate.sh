# Sourced by scripts/<model>/eval.sh: one policy server (SERVER) and one simulator client (CLIENT) per GPU.
GPUS=($GPUS)
mkdir -p "$OUT/logs"

port_free() {
  "$MODEL_PYTHON" -c 'import socket, sys
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("0.0.0.0", int(sys.argv[1])))' "$1" 2> /dev/null
}

run_gpu() {  # <index> <gpu>
  local port=$((PORT + $1)) server client
  port_free "$port" || { echo "port $port is in use, pass another --port" >&2; return 1; }
  export CUDA_VISIBLE_DEVICES=$2
  "${SERVER[@]}" --port "$port" --save-root "$OUT/server_$1" > "$OUT/logs/server_$1.log" 2>&1 &
  server=$!
  trap 'kill $server ${client:-} 2> /dev/null || true; wait $server 2> /dev/null || true' EXIT
  until curl --silent --fail "http://127.0.0.1:$port/healthz" > /dev/null; do
    kill -0 $server 2> /dev/null || { echo "server $1 stopped, see $OUT/logs/server_$1.log" >&2; return 1; }
    sleep 5
  done
  "${CLIENT[@]}" --port "$port" --out "$OUT" --shard "$1/${#GPUS[@]}" > "$OUT/logs/client_$1.log" 2>&1 &
  client=$!
  wait $client
}

trap 'kill $(jobs -p) 2> /dev/null || true' EXIT
PIDS=()
for i in "${!GPUS[@]}"; do
  run_gpu "$i" "${GPUS[$i]}" &
  PIDS+=($!)
done
STATUS=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" || { STATUS=1; echo "shard $i failed, see $OUT/logs/*_$i.log" >&2; }
done
"$MODEL_PYTHON" evaluation/summarize.py "$OUT" | tee "$OUT/summary.md"
exit $STATUS
