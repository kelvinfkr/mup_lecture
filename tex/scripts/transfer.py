"""Reference conversion, no training framework required. Run python scripts/transfer.py."""
from math import sqrt, prod, isclose
from dataclasses import dataclass

@dataclass(frozen=True)
class Plan:
    d: int
    layers: int
    alpha: float = 1.
    hidden_lr: float = 3e-4
    hidden_wd: float = .1
    input_lr: float = 3e-4
    input_wd: float = .1
    output_lr: float = 3e-4
    output_wd: float = .1
    norm_lr: float = 3e-4
    def __post_init__(self):
        if self.d<=0 or self.d%64 or self.layers<=0 or not .5<=self.alpha<=1:
            raise ValueError('positive width divisible by 64, positive depth, .5 <= alpha <= 1')
    @property
    def r(self): return self.d/512
    @property
    def q(self): return self.layers/12
    def groups(self, wd_rule="retention"):
        """Each entry = (peak lr, code wd on eligible parameters, init std multiplier).
        Set wd=0 for every original no-decay group. Untied direct readout only."""
        if wd_rule not in ("retention","inverse_width"): raise ValueError(wd_rule)
        depth=self.q**(self.alpha-1)
        shrink_factor=1/self.r if wd_rule=="inverse_width" else 1
        def row(lr,wd,factor,init):
            return lr*factor,wd*shrink_factor/factor,init
        return dict(hidden=row(self.hidden_lr,self.hidden_wd,depth/sqrt(self.r),1/sqrt(self.r)),
                    input=row(self.input_lr,self.input_wd,1.,1.),
                    readout=row(self.output_lr,self.output_wd,1/self.r,1/self.r),
                    branch_norm=(self.norm_lr*depth,0.,1.),
                    final_norm=(self.norm_lr,0.,1.))
    def residual(self): return self.q**(-self.alpha)
    def heads(self): return self.d//64

def wsd(t):
    if not 1<=t<=10000: raise ValueError(t)
    return min(t/1000,1.,(10000-t)/2000)

if __name__=="__main__":
    assert isclose(sum(map(wsd,range(1,10001))),8500)
    for run,d,L in [('B',512,12),('C',4096,12),('D',512,48),('E',4096,48)]:
        plan=Plan(d,L)
        print(run,plan.heads(),plan.residual(),plan.groups())
        for key in ['hidden','input','readout']:
            lr,wd,_=plan.groups()[key]
            assert isclose(lr*wd,3e-5)
            lr2,wd2,_=plan.groups("inverse_width")[key]
            assert isclose(lr2*wd2,3e-5/plan.r)
        for m,n in [(d,d),(4*d,d),(d,4*d)]:
            budget=plan.groups()['hidden'][0]*.2*sqrt(max(m,n))*sqrt(n/m)
            base=3e-4*.2*sqrt(max(m,n)/plan.r)*sqrt(n/m)
            assert isclose(budget,base)
    print('Retention',prod(1-wsd(t)*3e-5 for t in range(1,10001)))
