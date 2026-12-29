import pymupdf as fz, numpy as np, json
d=fz.open('/mnt/user-data/uploads/fc0bf887-e1_v5b92_prompt_fit.pdf');p=d[0]
dr=p.get_drawings()
EDGE={(0.949,0.663,0.0):'A3ctcaT',(0.969,0.769,0.322):'D1',(0.984,0.863,0.584):'A1',(0.231,0.49,0.847):'S-scratch',(0.576,0.725,0.918):'S1',(0.702,0.141,0.247):'WSfv4',(0.878,0.471,0.549):'AMT'}
METRICS=['pc_jsd_prompt_a_delta','onset_sim_prompt_a_delta','pc_jsd_prompt_b_delta','onset_sim_prompt_b_delta','ctnctr_delta','pcs_delta','mctd_delta','coupling_delta']
# panel boxes: x ranges and rows
XR=[(30,130),(152,255),(275,378),(397,500)]
def panel(x,y):
    if y>195: return None
    r=0 if y<100 else 1
    for i,(a,b) in enumerate(XR):
        if a<=x<=b: return r*4+i
# y calibration from tick labels
ticks={i:[] for i in range(8)}
for b in p.get_text('dict')['blocks']:
    for l in b.get('lines',[]):
        for s in l['spans']:
            t=s['text'].strip().replace('−','-')
            try: v=float(t)
            except: continue
            x0,y0,x1,y1=s['bbox']; yc=(y0+y1)/2
            pi=panel(x1+10,yc)
            ticks[pi].append((yc,v))
cal={}
for i,t in ticks.items():
    t=np.array(sorted(t)); a,b=np.polyfit(t[:,0],t[:,1],1); cal[i]=(a,b)
    res=t[:,1]-(a*t[:,0]+b); assert abs(res).max()<1e-3,(i,res)
Y=lambda i,y: cal[i][0]*y+cal[i][1]
key=lambda c: tuple(round(v,3) for v in c)
out={m:{} for m in METRICS}
boxes={}
for x in dr:
    if x['type']=='s' and x.get('color') and key(x['color']) in EDGE and abs(x['width']-0.8)<0.05:
        s=EDGE[key(x['color'])]
        for it in x['items']:
            if it[0]!='l': continue
            (p0,p1)=it[1],it[2]
            pi=panel((p0.x+p1.x)/2,(p0.y+p1.y)/2)
            if pi is None: continue
            boxes.setdefault((pi,s),{'v':[],'h':[]})
            if abs(p0.x-p1.x)<0.01: boxes[(pi,s)]['v'].append((p0.x,min(p0.y,p1.y),max(p0.y,p1.y)))
            else: boxes[(pi,s)]['h'].append((min(p0.x,p1.x),max(p0.x,p1.x),p0.y))
res={}
for (pi,s),g in boxes.items():
    xs=[h[0] for h in g['h']]+[h[1] for h in g['h']]
    # box outline: rectangle edges; whiskers: vertical lines at centre
    ys=[v[1] for v in g['v']]+[v[2] for v in g['v']]+[h[2] for h in g['h']]
    lo,hi=max(ys),min(ys)   # pdf y down
    # box rect from fill
    xw=sorted(v[0] for v in g['v'])[0]
    res[(pi,s)]=dict(xw=xw,wlo=Y(pi,lo),whi=Y(pi,hi),v=g['v'],h=g['h'])
# box fill rects
for x in dr:
    if x['type'] in('f','fs') and x.get('fill') and x['rect'].height>0 and x['rect'].y1<195:
        r=x['rect']; pi=panel((r.x0+r.x1)/2,(r.y0+r.y1)/2)
        for k,v in res.items():
            if k[0]==pi and abs((r.x0+r.x1)/2-v['xw'])<0.6 and r.width>5:
                if 'q1' not in v and x['type']=='f' and key(x['fill'])!=(1.0,1.0,1.0):
                    v['q3']=Y(pi,r.y0); v['q1']=Y(pi,r.y1); v['xc']=(r.x0+r.x1)/2
# medians: dark lines width 1.1
for x in dr:
    if x['type']=='s' and key(x['color'])==(0.145,0.137,0.137) and abs((x['width'] or 0)-1.1)<0.05:
        for it in x['items']:
            p0,p1=it[1],it[2]; pi=panel((p0.x+p1.x)/2,p0.y)
            for k,v in res.items():
                if k[0]==pi and 'xc' in v and abs((p0.x+p1.x)/2-v['xc'])<1: v['med']=Y(pi,p0.y)
# means: white diamonds with dark edge (fs white, width 0.7)
for x in dr:
    if x['type']=='fs' and key(x['fill'])==(1.0,1.0,1.0) and abs((x['width'] or 0)-0.7)<0.05:
        r=x['rect']; pi=panel((r.x0+r.x1)/2,(r.y0+r.y1)/2)
        if pi is None: continue
        for k,v in res.items():
            if k[0]==pi and 'xc' in v and abs((r.x0+r.x1)/2-v['xc'])<1: v['mean']=Y(pi,(r.y0+r.y1)/2)
final={}
for (pi,s),v in sorted(res.items()):
    final.setdefault(METRICS[pi],{})[s]={k:round(v[k],5) for k in ('wlo','q1','med','q3','whi','mean') if k in v}
json.dump(final,open('stats.json','w'),indent=1)
for m in METRICS:
    print(m); [print('  ',s,final[m][s]) for s in final[m]]
