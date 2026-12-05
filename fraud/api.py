"""Local demonstration REST API; not a bank decision service."""
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from fraud.inference import Scorer

class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(10)
        super().setup()
    def send_json(self,status,result):
        body=json.dumps(result,allow_nan=False).encode()
        self.send_response(status); self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        self.send_json(200,{"healthy":True}) if self.path=="/health" else self.send_json(404,{"error":"not found"})
    def do_POST(self):
        if self.path!="/score": return self.send_json(404,{"error":"not found"})
        try:
            n=int(self.headers.get("Content-Length","0"))
            if not 0<n<=16384: raise ValueError("invalid request size")
            row=json.loads(self.rfile.read(n))
            self.send_json(200,self.server.scorer.predict(row))
        except (ValueError,TypeError,UnicodeError):
            self.send_json(400,{"error":"invalid transaction"})

if __name__=="__main__":
    server=HTTPServer((os.getenv("HOST","127.0.0.1"),int(os.getenv("PORT","8080"))),Handler)
    server.scorer=Scorer()
    server.serve_forever()
