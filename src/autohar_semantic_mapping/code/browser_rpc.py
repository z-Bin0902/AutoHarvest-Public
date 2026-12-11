"""Exercise actual Firefox playback/seek/rate in an owned, isolated profile."""
from pathlib import Path
import base64,json,os,socket,subprocess,time

ROOT=Path(__file__).resolve().parents[1]

class Marionette:
    def __init__(self,port):
        self.socket=socket.create_connection(('127.0.0.1',port),timeout=10);self.socket.settimeout(25);self.seq=0
        self.hello=self.receive()
    def receive(self):
        size=b''
        while True:
            c=self.socket.recv(1)
            if not c:raise RuntimeError('Browser connection closed')
            if c==b':':break
            size+=c
        data=b''
        while len(data)<int(size):data+=self.socket.recv(int(size)-len(data))
        return json.loads(data)
    def call(self,name,args=None):
        self.seq+=1;data=json.dumps([0,self.seq,name,args or {}]).encode()
        self.socket.sendall(str(len(data)).encode()+b':'+data)
        while True:
            result=self.receive()
            if result[0]==1 and result[1]==self.seq:break
        if result[2]:raise RuntimeError(str(result[2]))
        value=result[3]
        return value.get('value',value) if isinstance(value,dict) else value
    def js(self,script):return self.call('WebDriver:ExecuteScript',dict(script=script,args=[],newSandbox=False,sandbox='default'))

