import json,sys
def show(d,ind=0,maxlist=2):
    if isinstance(d,dict):
        items=list(d.items())
        if len(items)>40:
            print(" "*ind+"<dict with %d keys; first: %s>"%(len(items),str(items[0])[:200])); return
        for k,v in items:
            if isinstance(v,(dict,)):
                print(" "*ind+str(k)+":"); show(v,ind+2)
            elif isinstance(v,list):
                print(" "*ind+str(k), "list", len(v), str(v[:maxlist])[:300])
            else: print(" "*ind+str(k), "=", str(v)[:300])
    else: print(str(d)[:500])
for p in sys.argv[1:]:
    print("#####",p); show(json.load(open(p)))
