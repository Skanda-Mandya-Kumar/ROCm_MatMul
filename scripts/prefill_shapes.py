import argparse
p=argparse.ArgumentParser()
p.add_argument("--hidden",type=int,default=768)
p.add_argument("--ffn",type=int,default=3072)
p.add_argument("--tokens",type=int,nargs="+",default=[32,128,512])
a=p.parse_args()
print("operation,m,n,k")
for s in a.tokens:
    for name,n,k in [("qkv",3*a.hidden,a.hidden),("output",a.hidden,a.hidden),("gate_up",2*a.ffn,a.hidden),("down",a.hidden,a.ffn)]:
        print(f"{name},{s},{n},{k}")
