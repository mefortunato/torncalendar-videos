import numpy as np, wave
SR=44100; BPM=92; B=60/BPM
cuts=np.load('/tmp/wv/cuts.npy'); T=cuts[-1]+1.2
n=int(T*SR); t=np.arange(n)/SR; out=np.zeros(n)
rng=np.random.default_rng(3)
def note(f): return 440*2**((f-69)/12)
def lp(x,a):  # one-pole lowpass
    y=np.empty_like(x); acc=0.0
    for i in range(len(x)): acc+=a*(x[i]-acc); y[i]=acc
    return y
# chords (midi) per 2 bars: Am F C G
prog=[[57,60,64],[53,57,60],[48,55,64],[55,59,62]]
bar=4*B
# pad
pad=np.zeros(n)
for k in range(int(T/(2*bar))+1):
    s0=int(k*2*bar*SR); s1=min(n,int((k+1)*2*bar*SR)+int(0.5*SR))
    if s0>=n: break
    tt=np.arange(s1-s0)/SR; env=np.minimum(1,tt/0.8)*np.minimum(1,(tt[::-1])/0.6)
    for m in prog[k%4]:
        for det in (-0.07,0.07):
            ph=2*np.pi*note(m+det)*tt
            pad[s0:s1]+=env*(np.sin(ph)+0.3*np.sin(2*ph)+0.12*np.sin(3*ph))/6
pad=np.convolve(pad,np.ones(40)/40,'same')
out+=0.22*pad
# Karplus-Strong plucks, 8th notes arpeggio
def pluck(f,dur=1.2):
    N=int(SR/f); buf=rng.uniform(-1,1,N); L=int(dur*SR); y=np.zeros(L)
    for i in range(L):
        y[i]=buf[i%N]; buf[i%N]=0.497*(buf[i%N]+buf[(i+1)%N])
    return y*np.exp(-np.arange(L)/SR*2.2)
cache={}
step=B/2; i=0
while i*step<T-0.5:
    tt=i*step; k=int(tt/(2*bar)); ch=prog[k%4]
    m=[ch[0]+12,ch[1]+12,ch[2]+12,ch[1]+12][i%4]
    if tt>=cuts[6]-0.01: m+=12 if i%4==2 else 0  # lift for Mars section
    if m not in cache: cache[m]=pluck(note(m))
    p=cache[m]; s0=int(tt*SR); e=min(n,s0+len(p)); vel=0.55 if i%2==0 else 0.38
    if tt>=cuts[1]: out[s0:e]+=vel*0.32*p[:e-s0]
    elif i%2==0: out[s0:e]+=0.25*p[:e-s0]
    i+=1
# soft kick on beats 1 and 3 from shot 2; heartbeat feel
kl=int(0.35*SR); kt=np.arange(kl)/SR
kick=np.sin(2*np.pi*(48*kt+40*(1-np.exp(-kt*30))/30))*np.exp(-kt*9)
j=0
while j*B<T-0.5:
    tt=j*B
    if tt>=cuts[1]-0.01 and j%2==0:
        s0=int(tt*SR); e=min(n,s0+kl); out[s0:e]+=0.5*kick[:e-s0]
    j+=1
# swell before Mars section and soft impact on each cut
for c in cuts[1:-1]:
    s0=int(c*SR); L=int(0.6*SR); e=min(n,s0+L)
    hit=rng.normal(0,1,L); hit=np.convolve(hit,np.ones(30)/30,'same')*np.exp(-np.arange(L)/SR*7)
    out[s0:e]+=0.12*hit[:e-s0]
c=cuts[6]; s1=int(c*SR); L=int(2*B*SR); s0=s1-L
sw=np.convolve(rng.normal(0,1,L),np.ones(60)/60,'same')*np.linspace(0,1,L)**2
out[s0:s1]+=0.35*sw
# master: fade, soft clip, normalize
fade=np.ones(n); fl=int(1.2*SR); fade[-fl:]=np.linspace(1,0,fl); fade[:int(0.05*SR)]=np.linspace(0,1,int(0.05*SR))
out=np.tanh(out*1.4)*fade; out/=np.abs(out).max()*1.12
st=np.stack([out, np.roll(out,int(0.012*SR))],1)
with wave.open('/tmp/wv/music.wav','wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((st*32767).astype(np.int16).tobytes())
print('music',T)
