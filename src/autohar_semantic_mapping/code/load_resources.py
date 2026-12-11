"""Low-frequency /proc resource samples; no additional runtime dependency."""
import os,time
from pathlib import Path
class ResourceSampler:
    def __init__(self):
        self.last={};self.cpu_last=None;self.ticks=os.sysconf('SC_CLK_TCK');self.page=os.sysconf('SC_PAGE_SIZE')
    def descend(self,pid):
        result=[pid]
        # Best effort only: children spawned by other threads may not appear here.
        # Whole-system CPU remains complete; never treat these groups as exhaustive.
        try:
            for child in (Path('/proc')/str(pid)/'task'/str(pid)/'children').read_text().split():
                result.extend(self.descend(int(child)))
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
        return result
    def sample(self,children):
        now=time.monotonic();items=[]
        for role,p in children:
            if p.poll() is not None:continue
            for pid in self.descend(p.pid):
                root=Path('/proc')/str(pid)
                try:
                    fields=(root/'stat').read_text().rsplit(')',1)[1].split()
                    ticks=int(fields[11])+int(fields[12]);prior=self.last.get(pid)
                    cpu=0. if prior is None else 100*(ticks-prior[0])/self.ticks/(now-prior[1])
                    self.last[pid]=(ticks,now);rss=int((root/'statm').read_text().split()[1])*self.page/2**20
                    items.append(dict(role=role,pid=pid,cpu_percent=cpu,rss_mib=rss))
                except (FileNotFoundError,PermissionError,ProcessLookupError):pass
        vals=[int(v) for v in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]]
        total=sum(vals);idle=vals[3]+vals[4];cpu=0.
        if self.cpu_last:
            dt=total-self.cpu_last[0]
            if dt:cpu=100*(1-(idle-self.cpu_last[1])/dt)
        self.cpu_last=(total,idle)
        memory={line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()}
        return dict(process_tree_scope='main_thread_children_only',mono_ns=time.monotonic_ns(),system_cpu_percent=cpu,system_available_mib=memory['MemAvailable']/1024,processes=items)
