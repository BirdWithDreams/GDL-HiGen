import threading,time,json
from pathlib import Path
import torch
class MemoryMonitor:
    def __init__(self,directory):
        self.directory=Path(directory);self.stop=threading.Event();self.lock=threading.Lock()
        self.device=torch.cuda.current_device();free,total=torch.cuda.mem_get_info(self.device)
        self.total=total;self.minimum_free=free;self.samples=0;self.error=None
        # 2026-11-24: also accept a 2g (48GB) slice; Ego2 exceeds the 24GB 1g slice (allocator assert on MIG).
        assert 20*1024**3<total<26*1024**3 or 44*1024**3<total<50*1024**3,('Expected 24GB or 48GB MIG slice',total)
        self.thread=threading.Thread(target=self.sample,daemon=True);self.thread.start()
    def sample(self):
        torch.cuda.set_device(self.device)
        while not self.stop.is_set():
            try:
                free,total=torch.cuda.mem_get_info(self.device)
                with self.lock:
                    self.minimum_free=min(self.minimum_free,free);self.samples+=1
                    row={'utc_unix':time.time(),'slice_total_bytes':total,'slice_used_bytes':total-free,'slice_peak_used_sampled_bytes':total-self.minimum_free,'samples':self.samples}
                with (self.directory/'gpu_memory.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            except Exception as e:self.error=repr(e);break
            self.stop.wait(.5)
    def metrics(self):
        if self.error:raise RuntimeError('GPU memory telemetry failed: '+self.error)
        free,total=torch.cuda.mem_get_info(self.device)
        with self.lock:self.minimum_free=min(self.minimum_free,free);minimum=self.minimum_free
        return {'memory/process_peak_allocated_GiB':torch.cuda.max_memory_allocated(self.device)/1024**3,
            'memory/process_peak_reserved_GiB':torch.cuda.max_memory_reserved(self.device)/1024**3,
            'memory/slice_peak_used_sampled_GiB':(total-minimum)/1024**3,
            'memory/slice_min_free_sampled_GiB':minimum/1024**3,'memory/slice_total_GiB':total/1024**3}
    def close(self):self.stop.set();self.thread.join(timeout=2)
