#!/usr/bin/env python3
# Pure-python GGUF tensor-type summary (no numpy). Usage: gguf_types.py model.gguf [--all]
import struct, sys, collections
T = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',30:'BF16'}
def rd(f, fmt): return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
def rstr(f): return f.read(rd(f,'Q')).decode('utf-8','replace')
SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def rval(f, t):
    if t in (0,1,2,3,4,5,6,7,10,11,12):
        return rd(f, {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[t])
    if t == 8: return rstr(f)
    if t == 9:
        at = rd(f,'I'); n = rd(f,'Q')
        if at in SZ: f.seek(SZ[at]*n, 1); return f'<array {n}>'
        return [rval(f, at) for _ in range(n)][:3]
    raise ValueError(t)
f = open(sys.argv[1], 'rb')
assert f.read(4) == b'GGUF'; ver = rd(f,'I'); nt = rd(f,'Q'); nkv = rd(f,'Q')
kv = {}
for _ in range(nkv):
    k = rstr(f); kv[k] = rval(f, rd(f,'I'))
for k in ('general.name','general.file_type','general.quantization_version'):
    print(k, kv.get(k))
cnt = collections.Counter(); byt = collections.Counter()
for _ in range(nt):
    name = rstr(f); nd = rd(f,'I'); dims = [rd(f,'Q') for _ in range(nd)]; t = rd(f,'I'); rd(f,'Q')
    tn = T.get(t, str(t)); n = 1
    for d in dims: n *= d
    cnt[tn] += 1
    if '--all' in sys.argv or not name.startswith('blk.') or tn not in ('Q4_0','F32'):
        print(f'{name:40s} {tn:6s} {dims}')
print('tensors', nt, dict(cnt))
