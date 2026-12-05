import json
import threading
import unittest
import urllib.request
import urllib.error
from http.server import HTTPServer
from fraud.api import Handler

class Fake:
    def predict(self,row):
        if row!={"x":1}: raise ValueError()
        return {"risk":.2,"flag":False}

class ApiTests(unittest.TestCase):
    def test_http(self):
        server=HTTPServer(("127.0.0.1",0),Handler)
        server.scorer=Fake()
        worker=threading.Thread(target=server.serve_forever)
        worker.start()
        url=f"http://127.0.0.1:{server.server_port}"
        try:
            with urllib.request.urlopen(url+"/health") as response:
                self.assertTrue(json.load(response)["healthy"])
            req=urllib.request.Request(url+"/score",data=b'{"x":1}')
            with urllib.request.urlopen(req) as response:
                self.assertEqual(json.load(response)["risk"],.2)
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(urllib.request.Request(url+"/score",data=b'{}'))
            self.assertEqual(error.exception.code,400)
            for body in (b'{"x":0,"x":1}', b'not-json', b'['*1200+b']'*1200):
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(urllib.request.Request(url+"/score",data=body))
                self.assertEqual(error.exception.code,400)
        finally:
            server.shutdown();worker.join();server.server_close()
