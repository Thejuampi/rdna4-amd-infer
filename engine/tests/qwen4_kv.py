"""Exercise real gfx1201 QSA selection and mapped KV at high positions without a long prompt.
Run with ROCm DLLs on PATH and pass the path to qwen4.hsaco.
"""
import ctypes as c, os, struct, sys, time, statistics
P,I,R=c.c_void_p,c.c_uint,c.byref
lib=c.CDLL(os.environ.get('IE_HIP_DLL','amdhip64_7.dll'))
def hip(name,*args):
    err=getattr(lib,'hip'+name)(*args)
    if err: raise RuntimeError(name,err)
hip('Init',0)
hip('SetDevice',0)
module=P()
hip('ModuleLoad',R(module),os.fsencode(os.path.abspath(sys.argv[1])))
def buf(n):
    p=P()
    hip('Malloc',R(p),n)
    hip('Memset',p,0,n)
    return p
def put(dst,src):
    hip('Memcpy',dst,R(src),c.sizeof(src),1)
def read(src,typ):
    v=typ()
    hip('Memcpy',R(v),src,c.sizeof(v),2)
    return v
def kernel(name,grid,*params):
    f=P()
    hip('ModuleGetFunction',R(f),module,name.encode())
    args=(P*len(params))(*map(c.addressof,params))
    def launch():
        hip('ModuleLaunchKernel',f,*grid,256,1,1,0,None,args,None)
        return params
    return launch
stride=65536
hot=16384
pages=(262144-hot)//4096
host=P()
hip('HostMalloc',R(host),pages*4096*576,0)
cold=buf(pages*8)
put(cold,(P*pages)(*(host.value+i*4096*576 for i in range(pages))))
# Zero queries imply uniform attention. Distinct page values catch bad addressing.
for i in range(pages):
    block=bytes(288)+(struct.pack('<e',i+1)+bytes([0x99])*16)*16
    c.memmove(host.value+i*4096*576,block*4096,4096*576)
kv,stage,mapping,items=buf(hot*576),buf(8192*2304),buf(stride*4),buf(8193*4)
pos,ids,scores,tmp,q=buf(4),buf(2048),buf(stride*4),buf(16*32*258*4),buf(4096*4)
query,pool=buf(512*4),buf(stride*256)
table=buf(16*8)
put(table,(P*16)(*(pool.value+i*4096*256 for i in range(16))))
put(query,c.c_float(1))
base=buf(4)
offset=I(0)
calls=[kernel('scores',(stride//8,1,1),query,table,scores,I(stride),base,offset),
       kernel('select512',(1,1,1),scores,ids,I(stride),base,offset),
       kernel('reset_stage',(256,1,1),mapping,items,I(stride),pos,I(1),I(hot)),
       kernel('mark_stage',(1,1,1),ids,mapping,items,pos,I(hot)),
       kernel('stage_kv',(513,1,1),cold,stage,mapping,items,pos,I(1),I(hot)),
       kernel('attend',(4,1,4),q,kv,cold,I(hot),stage,mapping,ids,tmp,base,offset)]
for n in [131071,131072,262143,262144]:
    offset.value=128 if n%4==0 else 0
    put(base,I(n-1-offset.value))
    put(pos,I(n-1))
    full=n//4
    # Include the final complete group and spread the other reads over the tail.
    chosen=[full-1-i*((full-hot//4)//512) for i in range(512)]
    # The last group wins outright. One extra tied group must lose by position.
    keys=(c.c_uint16*(stride*128))()
    for i in chosen:keys[128*i]=0x3c00
    keys[128*(full-1)]=0x4000
    keys[128*(full-2)]=0x3c00
    put(pool,keys)
    for f in calls:f()
    hip('DeviceSynchronize')
    assert set(read(ids,I*512))==set(chosen)
    a=read(tmp,c.c_float*(16*32*258))
    def value(p):return 1+(p-hot)//4096
    expected=4*sum(value(4*g) for g in chosen)+(n%4)*value(n-1)
    for h in range(16):
        parts=[(h*32+i)*258 for i in range(32)]
        assert sum(a[i+257] for i in parts)==2048+n%4
        assert all(sum(a[i+j] for i in parts)==expected for j in range(256))
    print('PASS',n,'selected groups, mapped values and attention sums')
    if n%4:continue
    times=[]
    start=time.monotonic()
    while time.monotonic()-start<2.55:
        t=time.perf_counter()
        for _ in range(20):
            for f in calls:f()
        hip('DeviceSynchronize')
        times.append((time.perf_counter()-t)*50)
    print('Median ms per layer, scores + selection + staging + attention only',round(statistics.median(times),3))
hip('HostFree',host)

# Exercise the worst-case work list. All 1024 tokens choose the same
# eight experts. Every slot must appear exactly once under the right ID.
routes = buf(8192 * 4)
put(routes, (I * 8192)(*(i % 8 for i in range(8192))))
work = buf((1 + 18 * 512) * 4)
kernel('groupwork', (256, 1, 1), routes, work, I(1024))()
hip('DeviceSynchronize')
records = read(work, I * (1 + 18 * 512))
assert records[0] == 512
seen = []
for tile in range(records[0]):
    start_record = 1 + 18 * tile
    expert, count = records[start_record:start_record + 2]
    assert count == 16
    for slot in records[start_record + 2:start_record + 2 + count]:
        assert slot % 8 == expert
        seen.append(slot)
assert sorted(seen) == list(range(8192))
print('PASS 1024-token routing with concentrated experts')

# Exercise the draft-only shortlist, including both ends of the dynamic
# range, special tokens and the last lane of the reduced vocabulary.
logits = buf(248320 * 4)
put(logits, (c.c_float * 248320)(*range(248320)))
short = buf(52992 * 4)
kernel('shortlist', (153, 1, 1), logits, short)()
hip('DeviceSynchronize')
mapping = list(read(short, I * 52992))
expected = list(range(24576)) + list(range(247808, 248320))
for first in range(24576, 247808, 16):
    expected.extend([first + 15, first + 14])
assert mapping == expected
scratch, winner = buf(1024), buf(4)
for final in (0, 1):
    kernel('winners', (1 if final else 256, 1, 1), logits, scratch,
           winner, I(final), short, I(52992))()
hip('DeviceSynchronize')
assert read(winner, I).value == mapping[-1]
print('PASS draft vocabulary mapping and target ID recovery')
