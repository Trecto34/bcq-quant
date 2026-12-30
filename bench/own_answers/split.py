#!/usr/bin/env python3
"""Paired KL by token kind and domain on the thinking test: split.py A.kl B.kl, run in the THINK_DIR. Not tests/eval6/ci.py: that counts the pad tokens after a cut answer."""
import json,sys,numpy as np
m=json.load(open('think.meta.json'));K=np.load('think.kind.npy')[:,1:];d=np.array(m['domains']);r=np.random.default_rng(0)
A,B=[np.fromfile(f,np.float32).reshape(-1,4)[:,0].reshape(K.shape).astype(float) for f in sys.argv[1:3]]
def row(n,M,c):
    a,b,w=(A*M)[c].sum(1),(B*M)[c].sum(1),M[c].sum(1);g=d[c];bs=[]
    for _ in range(4000):
        i=np.concatenate([r.choice(np.where(g==x)[0],(g==x).sum()) for x in np.unique(g)]);bs.append((a[i].sum()-b[i].sum())/w[i].sum())
    p=(a.sum()-b.sum())/w.sum();lo,hi=np.percentile(bs,[2.5,97.5])
    print(f'{n:14s} tokens {int(w.sum()):6d}  A {a.sum()/w.sum():.4f}  B {b.sum()/w.sum():.4f}  A-B {p:+.4f} [{lo:+.4f}, {hi:+.4f}]  median A {np.median(A[c][M[c]]):.4f} B {np.median(B[c][M[c]]):.4f}')
al=np.ones(len(d),bool);row('thinking',K==1,al);row('answer',K==2,al);row('both',K>0,al)
for x in sorted(set(d)): row(x,K>0,d==x)
