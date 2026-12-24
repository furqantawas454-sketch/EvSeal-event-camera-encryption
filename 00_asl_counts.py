"""Event counts per millisecond of the ASL-DVS letters (copy on Hugging Face with 1 s windows). Reads only the time column."""
import pyarrow.parquet as pq,numpy as np
from huggingface_hub import HfFileSystem
from concurrent.futures import ThreadPoolExecutor
def part(a):
    s,k,n=a; fs=HfFileSystem(); f=pq.ParquetFile(fs.open(f'datasets/papo1011/ASL-DVS/data/{s}-00000-of-00001.parquet',block_size=1<<20)); o=[]
    for g in range(k,f.metadata.num_row_groups,n):
        t=f.read_row_group(g,columns=['subject_id','label_id','recording_id','window_index','t']); c=t.column('t').combine_chunks(); v=c.values.to_numpy(zero_copy_only=False); of=c.offsets.to_numpy()
        for i in range(len(t)): o.append((s,t['subject_id'][i].as_py(),t['label_id'][i].as_py(),t['recording_id'][i].as_py(),t['window_index'][i].as_py(),np.bincount(np.minimum(v[of[i]:of[i+1]]//1000,999),minlength=1000).astype('u2')))
    return o
with ThreadPoolExecutor(12) as p: R=sum(p.map(part,[(s,k,6) for s in('test','train') for k in range(6)]),[])
np.savez_compressed(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'results','counts_ASL.npz'),split=[r[0] for r in R],person=[r[1] for r in R],y=[r[2] for r in R],rec=[r[3] for r in R],win=[r[4] for r in R],c=np.array([r[5] for r in R])); print(len(R))
