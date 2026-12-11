"""Bounded source-stamp association. Never reuse the latest image on a new scan."""
from collections import deque,OrderedDict
from .io import stamp


class PairCache:
    def __init__(self,max_clouds=64,max_cloud_bytes=268435456,max_delta_ns=60000000,max_images=3):
        self.clouds=deque();self.bytes=0;self.max_clouds=max_clouds;self.max_bytes=max_cloud_bytes
        self.max_delta=max_delta_ns;self.max_images=max_images;self.maps=OrderedDict()
        self.evicted_clouds=self.evicted_images=0

    def add_cloud(self,message):
        size=len(message.data)
        if size>self.max_bytes:return
        self.clouds.append(message);self.bytes+=size
        while len(self.clouds)>self.max_clouds or self.bytes>self.max_bytes:
            self.bytes-=len(self.clouds.popleft().data);self.evicted_clouds+=1

    def add_map(self,kind,message,arrival):
        key=(stamp(message),message.header.frame_id)
        item=self.maps.setdefault(key,dict(arrival=arrival));item[kind]=message
        while len(self.maps)>self.max_images:self.maps.popitem(last=False);self.evicted_images+=1

    def ready(self,now):
        for key,item in list(self.maps.items()):
            if now-item['arrival']>2.0:
                del self.maps[key];self.evicted_images+=1;continue
            if not all(k in item for k in ['labels','confidence']) or not self.clouds:continue
            target=key[0];stamps=[stamp(m) for m in self.clouds]
            if max(stamps)<target:continue
            idx=min(range(len(stamps)),key=lambda i:abs(stamps[i]-target))
            if abs(stamps[idx]-target)>self.max_delta:
                del self.maps[key];self.evicted_images+=1;continue
            del self.maps[key]
            return self.clouds[idx],item['labels'],item['confidence'],stamps[idx]-target
        return None
