# Throwaway: stands in for `elastic run`'s socket. Sends a state line on connect, then one per
# change (every 0.5 s here), and applies {"pause": bool} lines from any client.
import json, os, socket, sys, threading, time
path = sys.argv[1]
try: os.unlink(path)
except FileNotFoundError: pass
srv = socket.socket(socket.AF_UNIX); srv.bind(path); os.chmod(path, 0o600); srv.listen()
lock = threading.Condition(); state = {"seq": 0, "paused": False}; GiB = 1 << 30
def snapshot():
    s = state["seq"]; shrunk = (s // 4) % 2 == 1 and not state["paused"]
    return {"line": "state", "seq": s, "at": time.time(), "budget": 2*GiB if shrunk else 6*GiB,
            "full": 6*GiB, "floor": 2*GiB, "charged": 0, "pinned": 0, "footprint": (300 + s) << 20,
            "pressure": "normal", "paused": state["paused"], "games": ["Chess"] if shrunk else [],
            "last_resize": {"at": time.time(), "from": 6*GiB, "to": 2*GiB, "took_ms": 300,
                            "cause": {"kind": "game", "name": "Chess"} if not state["paused"] else {"kind": "paused"}, "met_deadline": True,
                            "still_pinned": 0}, "warming": False}
def tick():
    while True:
        time.sleep(0.5)
        with lock: state["seq"] += 1; lock.notify_all()
def client(conn):
    def reader():
        for line in conn.makefile():
            try:
                msg = json.loads(line)
                if set(msg) != {"pause"} or not isinstance(msg["pause"], bool): raise ValueError(line)
            except (ValueError, TypeError):
                conn.close(); return  # like the runtime, an unparseable request closes the connection
            print("client says", msg, flush=True)
            with lock: state["paused"] = msg["pause"]; state["seq"] += 1; lock.notify_all()
    threading.Thread(target=reader, daemon=True).start()
    seen = -1
    while True:
        with lock:
            lock.wait_for(lambda: state["seq"] != seen); seen = state["seq"]; line = json.dumps(snapshot())
        try: conn.sendall((line + "\n").encode())
        except OSError: return
threading.Thread(target=tick, daemon=True).start()
while True:
    conn, _ = srv.accept(); threading.Thread(target=client, args=(conn,), daemon=True).start()
