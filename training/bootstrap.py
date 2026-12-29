import numpy as np

def weighted_ap_batch(y,p,weights):
    """Exact weighted sklearn-style AP for many paired bootstrap draws, ties intact."""
    order=np.argsort(-p,kind='stable');scores=p[order];target=y[order]
    ends=np.r_[np.flatnonzero(np.diff(scores)),len(scores)-1]
    w=weights[:,order];tp=np.cumsum(w*target,axis=1)[:,ends]
    total=np.cumsum(w,axis=1)[:,ends]
    precision=np.divide(tp,total,out=np.zeros_like(tp,dtype=float),where=total>0)
    increments=np.diff(np.column_stack([np.zeros(len(w)),tp]),axis=1)
    positives=tp[:,-1];negatives=total[:,-1]-positives
    answer=np.divide(np.sum(increments*precision,axis=1),positives,
                     out=np.full(len(w),np.nan),where=(positives>0)&(negatives>0))
    return answer
