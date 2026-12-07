"""Mimics OpenRouter's streaming chat completions (SSE) closely enough to drive ChatOpenRouter.
Replays msa_script() turn by turn: reasoning delta → text deltas → tool-call deltas → finish + usage.
Records the request fields we care about (reasoning, provider, session_id, headers) in REQUESTS."""
import json, sys, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from reviewer.agent.scripts import msa_script

SCRIPT = msa_script(); TURN = {"n": 0}; REQUESTS: list = []

def chunks_for(msg):
    base = {"id": f"gen-{uuid.uuid4().hex[:12]}", "object": "chat.completion.chunk", "created": int(time.time()),
            "model": "nvidia/nemotron-mock", "provider": "MockProvider"}
    def c(delta, finish=None, usage=None):
        d = dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": finish}])
        if usage: d["usage"] = usage
        return d
    out = [c({"role": "assistant", "content": ""})]
    r = msg.additional_kwargs.get("reasoning_content")
    if r:
        for i in range(0, len(r), 25): out.append(c({"reasoning": r[i:i+25]}))
    text = msg.content or ""
    for i in range(0, len(text), 18): out.append(c({"content": text[i:i+18]}))
    for idx, tc in enumerate(msg.tool_calls or []):
        args = json.dumps(tc["args"])
        out.append(c({"tool_calls": [{"index": idx, "id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": ""}}]}))
        for i in range(0, len(args), 30):
            out.append(c({"tool_calls": [{"index": idx, "function": {"arguments": args[i:i+30]}}]}))
    out.append(c({}, finish="tool_calls" if msg.tool_calls else "stop",
                 usage={"prompt_tokens": 1500, "completion_tokens": 240, "total_tokens": 1740}))
    return out

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
        REQUESTS.append(({"path": self.path, "model": body.get("model"), "stream": body.get("stream"),
                                "reasoning": body.get("reasoning"), "provider": body.get("provider"),
                                "session_id": body.get("session_id"), "tools": len(body.get("tools") or []),
                                "x_title": self.headers.get("X-Title") or self.headers.get("x-title"),
                                "referer": self.headers.get("HTTP-Referer")}))
        if not body.get("tools") and body.get("messages") and not any(m.get("role") == "assistant" for m in body["messages"]):
            # like a real provider: with no tools offered, the model can only write text (the PLAN step)
            from langchain_core.messages import AIMessage
            nxt = SCRIPT[TURN["n"]] if TURN["n"] < len(SCRIPT) else None
            if nxt is not None and not nxt.tool_calls:          # the script brings its own plan
                msg = nxt; TURN["n"] += 1
            else:
                msg = AIMessage(content="Plan: 9.1 GL limits, AI, P&NC; 9.2 E&O limits; 9.3 cyber; 9.4 rating, NY, no RRGs; 9.5 notice.")
        else:
            msg = SCRIPT[TURN["n"]] if TURN["n"] < len(SCRIPT) else None; TURN["n"] += 1
        if msg is None:
            from langchain_core.messages import AIMessage; msg = AIMessage(content="done")
        self.send_response(200); self.send_header("content-type", "text/event-stream"); self.send_header("cache-control", "no-cache")
        self.send_header("transfer-encoding", "chunked"); self.end_headers()
        def w(s):
            b = s.encode(); self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n"); self.wfile.flush()
        for ch in chunks_for(msg):
            w("data: " + json.dumps(ch) + "\n\n"); time.sleep(0.01)
        w("data: [DONE]\n\n"); self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
    def log_message(self, *a): pass

def serve(port: int = 0) -> ThreadingHTTPServer:
    import threading
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    serve(8798); threading_wait = __import__("time").sleep
    while True: threading_wait(3600)
