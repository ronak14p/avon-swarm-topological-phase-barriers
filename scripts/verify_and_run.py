"""Reproduce all numerical claims and figures with a fixed random stream."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(MPLCONFIGDIR=str(ROOT / ".cache/mpl"), SOURCE_DATE_EPOCH="1704067200",
                  OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import hashlib
import itertools
import json
import sys
import numpy as np
import sympy as sp
import matplotlib as mpl
mpl.use("pdf")
from matplotlib import pyplot as plt


A = 1.25
X0 = -1.125
SEED = 35171
TOL = 1e-8
BLUE, RED, DARK, GOLD = "#007477", "#c74830", "#213552", "#b07916"
mpl.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "text.color": DARK,
                     "axes.labelcolor": DARK, "axes.edgecolor": DARK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.color": DARK, "ytick.color": DARK, "axes.titlelocation": "left",
                     "axes.titleweight": "bold", "axes.titlesize": 10,
                     "legend.frameon": False, "lines.linewidth": 1.8})


def save(fig, name, title):
    fig.savefig(ROOT / "figures" / (name + ".pdf"), bbox_inches="tight", pad_inches=.05,
                metadata={"Author": "Ronak Patel (Avon Labs)", "Title": title,
                          "CreationDate": None, "ModDate": None})
    plt.close(fig)


def symbolic():
    x, s, l, b, t = sp.symbols("x s l b t", real=True)
    q = sp.Rational
    vals = []
    for a in (1, q(5, 4)):
        v = q(1, 4) - x**2/2 + x**4/(4*a**2)
        g = sp.diff(v, x)
        assert sp.expand(g - x*(x**2/a**2-1)) == 0
        assert [sp.diff(v, x, n).subs(x, 0) for n in range(3)] == [q(1,4),0,-1]
        assert g.subs(x,a) == g.subs(x,-a) == 0 and g.diff(x).subs(x,a) == 2
        vals.append(str(v.subs(x,a)))
    assert vals == ["0", "-9/64"]
    assert sp.integrate(sp.sin(t)**4, (t,0,2*sp.pi))/(2*sp.pi) == q(3,8)
    drift = (1-l)*(1+s) - l*(s-s**3)
    assert sp.expand(drift-(1+s)*(1-5*l/4+l*(s-q(1,2))**2)) == 0
    assert sp.solve(drift.subs(s,q(1,2)),l) == [q(4,5)]
    assert sp.simplify((1-t/2)*(1-2*b*t)-b*(1-t)**2-(1-t/2-b)) == 0
    e0 = (q(9,8)**2-1)**2/4
    return dict(wells=vals, saddle="1/4", initial=str(e0), from_zero=str(q(1,4)-e0),
                threshold="4/5", lift_for_unit_gap="1/2", area_average="3/8")


def potential(x):
    return .25-.5*x*x+x**4/(4*np.where(x>0,A*A,1.))


def slope(x):
    return x*(x*x/np.where(x>0,A*A,1.)-1)


def ring(n):
    d = np.eye(n)-np.roll(np.eye(n),1,axis=1)
    return d.T @ d


def graph(k, factor):
    lap = ring(len(k))
    deg = np.sqrt(k)
    scaled = lap / np.outer(deg,deg)
    eig = np.linalg.eigvalsh(scaled)
    c = factor / eig[1]
    return c, c*lap, c*eig, 1/(5.75+c*eig[-1])


def energy(x,k,cl):
    return potential(x) @ k + .5*np.sum((x @ cl)*x,axis=-1)


def update(x,k,cl,h,lam):
    return np.clip(x-h*(lam*slope(x)+(1-lam)*(x-1)+(x @ cl)/k),-1.5,1.5)


def boundaries():
    # The eight-cycle has exact gap 2 - sqrt(2) before rescaling.
    lap = sp.Matrix(ring(8).astype(int).tolist())
    gap = 2-sp.sqrt(2)
    H = lap/gap-sp.eye(8)
    assert H.rank() == 6
    assert all(sp.simplify(v+1)==0 for v in H*sp.ones(8,1))
    eig = np.linalg.eigvalsh(np.asarray(H.evalf(),float))
    assert sum(eig<-1e-10)==1 and sum(abs(eig)<1e-10)==2
    counts = (1,2,3,1,2,3)

    def peak(order):
        return max(16*k-9*sum(order[:j]) for j,k in enumerate(order))

    peaks = [peak(order) for order in itertools.permutations(counts)]
    assert min(peaks)==peak(sorted(counts))
    # A concrete, non-vacuous instance of the finite-time probability bound.
    n, delta, M = 6, .5, 11.75
    h, alpha, b, R = 1/(2*M), .5, .2, 1.3
    q = 1-2*np.sqrt(R/n)
    B = (1+5.75/delta)**2/(4*q) + M/(2*delta**2)
    denom = 1-2*alpha*h*M
    C = denom**(-n/2)
    beta = alpha*h*(1-h*M/2-alpha)/denom
    Tmax = beta*b/(B*np.log(C))
    T = 1e-6
    assert T <= Tmax and n*289/16384 < b < R < n/4
    log_prob = np.log1p(4000*C)-alpha*(R-b)/T
    assert log_prob < -500000
    return dict(critical_index=1,critical_nullity=2,orders=len(peaks),
                independent_height=min(peaks)/64,
                finite_time_example=dict(Tmax=Tmax,T=T,log_upper=log_prob))


def trajectory(x,k,z):
    """Construct all world lines, including all nonparticipating slots."""
    n = len(k)
    base = np.exp(2j*np.pi*np.arange(n)/n)/np.sin(np.pi/n)
    chunks = []
    for i,ki in enumerate(k):
        j = (i+1)%n
        theta = np.linspace(0,2*np.pi*ki,128*ki+1)
        xy = np.tile(base,(len(theta),1))
        heights = np.zeros_like(xy.real)
        mid = (base[i]+base[j])/2
        axis = (base[i]-base[j])/2
        rad = axis*(np.cos(theta)+1j*x[i]*np.sin(theta))
        xy[:,i], xy[:,j] = mid+rad, mid-rad
        heights[:,i], heights[:,j] = z*np.sin(theta), -z*np.sin(theta)
        chunks.append(np.stack((xy.real,xy.imag,heights),axis=-1))
    paths = np.concatenate(chunks)
    i,j = np.triu_indices(n,1)
    rel = paths[:,i]-paths[:,j]
    gap = float(np.linalg.norm(rel,axis=2).min())
    if z == 0 and np.all(x!=0):
        angles = np.unwrap(np.angle(rel[:,:,0]+1j*rel[:,:,1]),axis=0)
        w = (angles[-1]-angles[0])/(2*np.pi)
        target = np.zeros((n,n))
        for r in range(n):
            a,b = sorted([r,(r+1)%n])
            target[a,b] = k[r]*np.sign(x[r])
        np.testing.assert_allclose(w,target[i,j],atol=1e-10,rtol=0)
        return gap, np.rint(w).astype(int).tolist()
    return gap, None


def geometry():
    k = np.array([1,2,3,1,2,3])
    n = len(k)
    policy = [np.full(n,X0),np.full(n,A),np.array([-1,.8,-.7,.6,1,-1.4])]
    records = [trajectory(x,k,0) for x in policy]
    hit = trajectory(np.zeros(n),k,0)[0]
    lifted = [trajectory(np.full(n,m),k,.5)[0] for m in np.linspace(X0,A,39)]
    assert hit < 1e-12 and abs(min(lifted)-1)<1e-12
    assert all(g >= 1-1e-12 for g,_ in records)
    return dict(turns=k.tolist(),pair_order="lexicographic",planar=records,
                planar_gate_gap=hit,lifted_min_gap=min(lifted))


def certificate(k):
    n = len(k)
    w = int(k.sum())
    c,cl,eig,h = graph(k,1.5)
    x = np.ones(n)
    np.testing.assert_allclose(energy(np.array([-x,X0*x,0*x,A*x]),k,cl),
                               w*np.array([0.,289/16384,.25,-9/64]),atol=2e-10)
    rng = np.random.default_rng(SEED+n)
    pts = rng.uniform(-1.5,1.5,(2048,n))
    m = pts @ k / w
    z2 = ((pts-m[:,None])**2) @ k
    slack = energy(pts,k,cl)-w*potential(m)-.5*(eig[1]-1)*z2
    assert slack.min() >= -1e-10
    p = rng.uniform(-1.1,1.1,n)
    v = rng.normal(size=n)
    fd = (energy(p+1e-6*v,k,cl)-energy(p-1e-6*v,k,cl))/2e-6
    error = abs(fd-(slope(p)*k+p@cl)@v)
    assert error < 1e-6
    row = dict(n=n, turns=k.tolist(), W=w, coupling=c, step=h, height=w/4,
               physical_height=2*w/4, initial_excess=2*w*3807/16384,
               index=int(sum(eig<1)), spectral_ratio=eig[1],
               min_slack=float(slack.min()), derivative_error=float(error))
    assert row["index"]==1
    return row


def train(k):
    n = len(k)
    _,cl,_,h = graph(k,1.5)
    rng = np.random.default_rng(SEED+n)
    initial = np.full((33,n),X0)
    initial[1:] += rng.uniform(-.1,.1,(32,n))
    direct = initial.copy()
    cont = initial.copy()
    trace = [[X0,X0]]
    switch = None
    bound = int(np.ceil((.5-initial.min())*6/h))
    for t in range(1,bound+1):
        direct = update(direct,k,cl,h,1.)
        cont = update(cont,k,cl,h,2/3)
        trace.append([direct[0,0],cont[0,0]])
        if cont.min() >= .5:
            switch=t
            break
    assert switch is not None and cont.max()<=A
    rate = .5*(A+.5)/A**2
    end = int(np.ceil(np.log((A-.5)/TOL)/(h*rate)))
    first = None
    for j in range(1,end+1):
        direct = update(direct,k,cl,h,1.)
        cont = update(cont,k,cl,h,1.)
        trace.append([direct[0,0],cont[0,0]])
        if first is None and np.max(np.abs(cont-A)) <= TOL:
            first = j
    assert first and np.max(np.abs(direct+1))<=TOL and np.max(abs(cont-A))<=TOL
    return dict(switch=switch, switch_bound=bound, refinement=first, refinement_bound=end,
                direct_success=int(sum(np.max(abs(direct-A),axis=1)<=TOL)),
                continuation_success=int(sum(np.max(abs(cont-A),axis=1)<=TOL)),
                direct_error_to_wrong=float(abs(direct+1).max()),
                continuation_error=float(abs(cont-A).max())), np.array(trace)


def barrier_plot():
    k = np.ones(8)
    n = len(k)
    fig,axes=plt.subplots(1,2,figsize=(6.35,2.45),layout="constrained")
    ms = np.linspace(-1,A,901)
    axes[0].plot(ms,potential(ms),color=DARK)
    for x in [-1,0,A]:
        axes[0].scatter(x,potential(np.array(x)),s=20,color=BLUE if x>0 else RED,zorder=3)
    axes[0].axhline(0,lw=.65,color=DARK,alpha=.5)
    axes[0].annotate("",xy=(-.57,.25),xytext=(-.57,0),
                     arrowprops=dict(arrowstyle="<->",color=RED))
    axes[0].text(-1.03,.14,"1/4",color=RED)
    axes[0].set(xlabel="Common amplitude",ylabel="Cost per turn",title="A   Synchronized path",
                xticks=[-1,0,1.25],yticks=[-9/64,0,.25],yticklabels=["−9/64","0","1/4"])
    _,cl,eig,_=graph(k,.5)
    u = np.cos(2*np.pi*np.arange(n)/n)*np.sqrt(2/n)
    r = np.sqrt(.5)
    theta = np.linspace(np.pi,0,801)
    detour = r*(np.cos(theta[:,None])/np.sqrt(n)+np.sin(theta[:,None])*u)
    y = energy(detour,k,cl)
    peak = max(y.max(),n*potential(np.array(-r/np.sqrt(n))),n*potential(np.array(r/np.sqrt(n))))
    assert peak <= n/4-.5**2/4+1e-10 and sum(eig<1)==3
    ax = axes[1]
    ax.plot(ms,n*potential(ms),color=DARK,label="Diagonal")
    ax.plot(detour.mean(axis=1),y,color=BLUE,label="Detour")
    ax.axhline(n/4-.5**2/4,color=RED,ls="--",lw=1,label="Proved ceiling")
    ax.set(xlim=(-.34,.34),ylim=(1.54,2.04),xlabel="Mean amplitude",ylabel="Total cost",
           title="B   Weak coupling, eight agents")
    ax.legend(fontsize=7,loc="lower center")
    save(fig,"barrier","The synchronized barrier and a transverse detour")
    return dict(ratio=.5, n=n, index=int(sum(eig<1)), detour_peak=float(peak),
                detour_ceiling=n/4-.5**2/4, diagonal_peak=n/4)


def threshold_plot(trace,sw):
    h = .1
    eps = np.geomspace(1e-5, .1, 21)
    lam = np.r_[.8-eps,.8,.81,1.]
    x = np.full(len(lam),X0)
    hits = np.zeros(len(x),dtype=int)
    for j in range(1,20001):
        x -= h*(lam*slope(x)+(1-lam)*(x-1))
        hits[(x>=.5)&(hits==0)]=j
    assert np.all(hits[:-3]>0) and np.all(hits[-3:]==0) and np.all(x[-3:]<=-.5)
    fig,axs=plt.subplots(1,2,figsize=(6.35,2.45),layout="constrained")
    ax=axs[0]
    ax.axvspan(0,sw,color=GOLD,alpha=.12)
    ax.axhline(0,color=DARK,lw=.7,ls=":")
    ax.axvline(sw,color=GOLD,lw=.8)
    ax.plot(trace[:,0],color=RED,label="Direct")
    ax.plot(trace[:,1],color=BLUE,label="Continuation")
    ax.set(title="A   Zero start, eight agents",xlabel="Gradient updates",ylabel="Amplitude",
           yticks=[-1,0,.5,A],xlim=(0,sw*3))
    ax.legend(fontsize=7,loc="center right",bbox_to_anchor=(1,.39))
    ax=axs[1]
    ax.loglog(eps,hits[:-3],"o",ms=3.5,color=BLUE,label="Computed")
    ax.loglog(eps,2*np.pi/(3*h*np.sqrt(eps)),color=DARK,ls="--",lw=1,label="Inverse square root")
    ax.set(title="B   Approach to arrest",xlabel=r"Distance $0.8-\lambda$",ylabel="Updates to 0.5")
    ax.legend(fontsize=7,loc="upper right")
    save(fig,"training","From zero and the critical slowdown")
    assert abs(h*np.sqrt(eps[0])*hits[0]-2*np.pi/3)<.005
    return dict(h=h,cap=20000,lambda_values=lam.tolist(),hits=hits.tolist(),
                final=x.tolist(),scaled=h*np.sqrt(eps[0])*float(hits[0]))


def noise():
    """A finite-horizon stress test, separate from the low-temperature theorem."""
    k = np.ones(6)
    _,cl,_,h = graph(k,1.5)
    rng = np.random.default_rng(SEED)
    temperatures = np.array([.15,.25,.4])
    x = np.full((3,256,6),X0)
    first = np.zeros(x.shape[:2],dtype=int)
    for t in range(1,4001):
        x = np.clip(x-h*(slope(x)+x@cl)+np.sqrt(2*h*temperatures[:,None,None])*
                    rng.standard_normal(x.shape),-1.5,1.5)
        first[(first==0)&(x.mean(axis=-1)>=0)] = t
    return dict(temperatures=temperatures.tolist(),step=h,replicates=256,steps=4000,
                hits=(first>0).sum(axis=1).tolist(),first_hit_or_zero=first.tolist())


def lift_plot():
    fig,axs=plt.subplots(1,3,figsize=(6.35,2.15),layout="constrained")
    t=np.linspace(0,2*np.pi,301)
    for ax,x,name in zip(axs,[-1,0,A],["A   Wrong sector","B   Planar contact","C   Target sector"]):
        ax.set_aspect("equal")
        ax.plot(np.cos(t),x*np.sin(t),color=BLUE if x>0 else RED)
        ax.scatter([1,-1],[0,0],color=[DARK,GOLD],s=28,zorder=3)
        if x:
            ax.annotate("",xy=(np.cos(1.25),x*np.sin(1.25)),xytext=(np.cos(.97),x*np.sin(.97)),
                        arrowprops=dict(arrowstyle="->",color=BLUE if x>0 else RED,lw=1.8))
        else:
            ax.scatter(0,0,s=45,marker="x",color=RED)
            ax.plot(np.cos(t),.5*np.sin(t),color=BLUE,lw=1.3,ls="--")
            ax.text(0,.74,"lifted section",ha="center",fontsize=8,color=BLUE)
        ax.set(xlim=(-1.45,1.45),ylim=(-1.47,1.47),title=name)
        ax.axis("off")
    save(fig,"exchange","Exchange loops and the lifted section at the collision")


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    for d in ("figures","data"):
        (ROOT/d).mkdir(exist_ok=True)
    out=dict(symbolic=symbolic(),boundary=boundaries(),geometry=geometry(),weak=barrier_plot(),cases=[],
             seed=SEED,tolerance=TOL,versions=[sys.version.split()[0],np.__version__,sp.__version__,mpl.__version__])
    for k in [np.ones(6,dtype=int),np.ones(8,dtype=int),np.full(12,2),np.ones(24,dtype=int),
              np.array([1,2,3,1,2,3])]:
        row=certificate(k)
        row["training"],trace=train(k)
        if len(k)==8:
            out["cutoff"]=threshold_plot(trace,row["training"]["switch"])
        out["cases"].append(row)
        print(row)
    lift_plot()
    out["noise"]=noise()
    print(out["weak"],out["symbolic"],out["cutoff"]["hits"],out["noise"]["hits"])
    data=ROOT/"data/results.json"
    data.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+"\n")
    outputs=[ROOT/rel for rel in (".gitignore","README.md","paper/main.tex","paper/main.pdf",
                                   "scripts/verify_and_run.py","scripts/replay.sh")]
    outputs += [data,*sorted((ROOT/"figures").glob("*.pdf"))]
    (ROOT/"SHA256SUMS.txt").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n"
        for p in sorted(outputs) if p.exists()))


if __name__=="__main__":
    main()
