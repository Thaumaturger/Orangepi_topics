import struct, sys, json, re, collections
f = open(sys.argv[1], 'rb')
def rd(fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))
def rstr(): (n,) = rd('Q'); return f.read(n).decode('utf-8', 'replace')
SC = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def rval(t):
    if t in SC: return rd(SC[t])[0]
    if t == 8: return rstr()
    if t == 9:
        (et,) = rd('I'); (n,) = rd('Q')
        return [rval(et) for _ in range(n)]
    raise ValueError(t)
magic, ver = rd('I')[0], rd('I')[0]
(nt,) = rd('Q'); (nkv,) = rd('Q')
meta = {}
for _ in range(nkv):
    k = rstr(); (t,) = rd('I'); v = rval(t)
    if isinstance(v, list) and len(v) > 100: v = f'<list {len(v)}>'
    meta[k] = v
# ggml type -> (block elems, block bytes)
TS = {0:(1,4),1:(1,2),2:(32,18),8:(32,34),12:(256,144),14:(256,210),30:(1,2),10:(256,84),11:(256,110),13:(256,176)}
TN = {0:'F32',1:'F16',2:'Q4_0',8:'Q8_0',12:'Q4_K',14:'Q6_K',30:'BF16'}
per = collections.defaultdict(int); per_t = collections.defaultdict(dict); other = {}
for _ in range(nt):
    name = rstr(); (nd,) = rd('I'); dims = rd('Q' * nd); (ty,) = rd('I'); (off,) = rd('Q')
    ne = 1
    for d in dims: ne *= d
    be, bb = TS[ty]; nbytes = ne // be * bb
    m = re.match(r'blk\.(\d+)\.(.*)', name)
    if m: per[int(m.group(1))] += nbytes; per_t[int(m.group(1))][m.group(2)] = (list(dims), TN.get(ty, ty))
    else: other[name] = (list(dims), TN.get(ty, ty), nbytes)
print(json.dumps({'meta': meta, 'per_layer_bytes': [per[i] for i in range(len(per))], 'other': other,
                  'layer5': per_t[5], 'layer4': per_t[4]}, indent=0))
