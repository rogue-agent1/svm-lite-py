#!/usr/bin/env python3
"""SVM classifier (linear, SGD)."""
import argparse,json,random
def svm_sgd(X,y,lr=0.01,epochs=1000,C=1.0):
    m=len(X[0]);w=[0.0]*m;b=0.0;n=len(X)
    for _ in range(epochs):
        for i in range(n):
            margin=y[i]*(sum(w[j]*X[i][j] for j in range(m))+b)
            if margin<1:
                for j in range(m): w[j]+=lr*(C*y[i]*X[i][j]-w[j]/n)
                b+=lr*C*y[i]
            else:
                for j in range(m): w[j]-=lr*w[j]/n
    return w,b
def main():
    p=argparse.ArgumentParser();p.add_argument("file");p.add_argument("--lr",type=float,default=0.01);p.add_argument("--epochs",type=int,default=1000)
    a=p.parse_args();data=json.load(open(a.file));X=data["X"];y=data["y"]
    w,b=svm_sgd(X,y,a.lr,a.epochs)
    preds=[1 if sum(w[j]*x[j] for j in range(len(w)))+b>=0 else -1 for x in X]
    acc=sum(1 for p,t in zip(preds,y) if p==t)/len(y)
    print(f"Weights: {[round(x,4) for x in w]}");print(f"Bias: {round(b,4)}");print(f"Accuracy: {acc:.2%}")
if __name__=="__main__": main()
