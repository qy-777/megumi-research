"""CPU replication from the deposited CSVs. Python 3.10+ standard library."""
from pathlib import Path
from statistics import mean,stdev
import csv, json, math, hashlib

from decimal import Decimal
root=Path(__file__).resolve().parent
def check():
 for line in (root/'SHA256SUMS').read_text().splitlines():
  digest,name=line.split('  ',1)
  if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest: raise ValueError(name)
def load(group,prefix):
 worlds={}
 header=None
 for seed in range(1,17):
  for shard in range(8):
   path=root/'data'/group/f'{prefix}_r{seed}_s{shard}.csv'
   with path.open() as stream:
    rows=csv.DictReader(stream)
    if header is None: header=rows.fieldnames
    if rows.fieldnames!=header: raise ValueError(path)
    count=0
    for row in rows:
     i=int(row['id'])
     if i!=512*shard+count or None in row or not all(math.isfinite(float(v)) for v in row.values()): raise ValueError((path,i))
     count+=1
     if seed==1: worlds[i]=[]
     if worlds[i] and row.get('N')!=worlds[i][0].get('N'): raise ValueError(path)
     worlds[i].append(row)
    if count!=512: raise ValueError(path)
 return worlds.values()
def avg(rows,k):
 return sum(float(r[k]) for r in rows)/16
def analyze():
 result={}
 for g,p in [('v3','a1a2'),('v3','b1b2'),('v3','c1c2'),('v5','a1_2x2'),('v5','c32'),('final_riv','p1r'),('final_riv','p2r')]:
  worlds=load(g,p)
  result[p]={}
  for n in sorted(set(w[0].get('N','all') for w in worlds)):
   batch=[w for w in worlds if w[0].get('N','all')==n]
   stats={'worlds':len(batch)}
   result[p][n]=stats
   for k in batch[0][0]:
    if k not in ('id','N'): stats[k]=mean(avg(w,k) for w in batch)
   if p in ('a1a2','a1_2x2'):
    for label in (['f0','f1','f2'] if p=='a1a2' else ['l0','l1','l2','l3']):
     def delta(w,key):
      base=label+'_'+key
      end=base+('3' if p=='a1a2' else '1')
      return float(sum(Decimal(r[end])-Decimal(r[base+'0']) for r in w)*100/16)
     d=[delta(w,'rb') for w in batch]
     se=stdev(d)/math.sqrt(len(d))
     stats[label]=dict(risk_pp=mean(d),normal95=[mean(d)-1.96*se,mean(d)+1.96*se],accuracy_pp=mean(delta(w,'mq') for w in batch),joint_pct=100*mean(int(x>.5 and delta(w,'mq')>.2) for x,w in zip(d,batch)))
   if p=='b1b2':
    stats['complementarity_pp']=100*(stats['b2_01']+stats['b2_10']-stats['b2_00']-stats['b2_11'])
   if p=='p2r':
    def total(w,i):return sum(Decimal(r['nw'+str(i)]) for r in w)
    stats['strict_wins']=sum(total(w,3)>max(total(w,1),total(w,2)) for w in batch)
 result['pooled_complementarity_pp']=mean(x['complementarity_pp'] for x in result['b1b2'].values())
 return result
if __name__=='__main__':
 check()
 print(json.dumps(analyze(),indent=2,sort_keys=True))
