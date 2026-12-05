"""Local demonstration REST API; not a bank decision service."""
import json
import os

def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result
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
            body = self.rfile.read(n)
            if len(body) != n:
                raise ValueError("incomplete request")
            row=json.loads(body, object_pairs_hook=unique_object)
            self.send_json(200,self.server.scorer.predict(row))
        except TimeoutError:
            self.send_json(408,{"error":"request timeout"})
        except (ValueError,TypeError,UnicodeError,RecursionError):
            self.send_json(400,{"error":"invalid transaction"})

if __name__=="__main__":
    server=HTTPServer((os.getenv("HOST","127.0.0.1"),int(os.getenv("PORT","8080"))),Handler)
    server.scorer=Scorer()
    server.serve_forever()
