# Throwaway: stands in for `elastic run`'s socket. Sends a state line on connect, then one per
# change (every 0.5 s here), and applies {"pause": bool} and
# {"game": {"bundle_id": str, "treat": bool}} lines from any client. Two fake apps declare no game
# category, so a client can mark them. Anything else closes the connection, like the runtime.
import json, os, re, socket, sys, threading, time
path = sys.argv[1]
try: os.unlink(path)
except FileNotFoundError: pass
srv = socket.socket(socket.AF_UNIX); srv.bind(path); os.chmod(path, 0o600); srv.listen()
lock = threading.Condition(); state = {"seq": 0, "paused": False, "marked": set()}; GiB = 1 << 30
APPS = {"com.apple.TextEdit": "TextEdit", "com.valvesoftware.steam": "Steam"}
BUNDLE_ID = re.compile(r"[A-Za-z0-9._-]{1,255}\Z")
def parse(msg):
    # Exactly one key, with the types the runtime requires.
    if not isinstance(msg, dict) or len(msg) != 1: raise ValueError(msg)
    if "pause" in msg and isinstance(msg["pause"], bool): return msg
    game = msg.get("game")
    if (isinstance(game, dict) and set(game) == {"bundle_id", "treat"} and isinstance(game["treat"], bool)
            and isinstance(game["bundle_id"], str) and BUNDLE_ID.match(game["bundle_id"])): return msg
    raise ValueError(msg)
def snapshot():
    s = state["seq"]; shrunk = (s // 4) % 2 == 1 and not state["paused"]
    budget = 2*GiB if shrunk else 6*GiB
    return {"line": "state", "seq": s, "at": time.time(), "budget": budget,
            "full": 6*GiB, "floor": 2*GiB, "charged": budget, "resident": budget - ((s % 64) << 20),
            "pinned": 0, "footprint": (20 + s % 64) << 20,
            "pressure": "normal", "paused": state["paused"], "games": (["Chess"] if shrunk else []) + sorted(APPS.get(i, i) for i in state["marked"]),
            "candidates": [{"bundle_id": i, "name": n, "marked": i in state["marked"]} for i, n in APPS.items()],
            "games_file_error": None,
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
                parse(msg)
            except (ValueError, TypeError):
                conn.close(); return  # like the runtime, an unparseable request closes the connection
            print("client says", msg, flush=True)
            with lock:
                if "pause" in msg: state["paused"] = msg["pause"]
                elif msg["game"]["treat"]: state["marked"].add(msg["game"]["bundle_id"])
                else: state["marked"].discard(msg["game"]["bundle_id"])
                state["seq"] += 1; lock.notify_all()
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
