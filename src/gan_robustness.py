"""
gan_robustness.py - IA-2 Topic 26: Evaluation of IDS Robustness Against GAN-Generated Attacks

Black-box IDSGAN attack (Lin et al., PAKDD 2022; re-implemented after the public IDSGAN code):
a Wasserstein GAN generator changes only the NON-functional, mutable features of malicious NSL-KDD
flows (attack semantics preserved; residual generator: x_adv = clip(x + m * G(x, z))), while a critic learns to imitate the black-box IDS from its
predicted labels. The generated traffic is used to evaluate 9 IDS models:

  classical  : Logistic Regression, Decision Tree, Random Forest, Naive Bayes, Linear SVM, kNN
  deep       : MLP (standard), MLP (PGD-AT), MLP (ACAT, from Topic 34)

Baselines  : random values in the same features; FP-PGD transferred from a surrogate MLP.
Metrics    : DR before/after, evasion increase rate EIR = 1 - DR_adv/DR_orig, per-category DR,
             perturbation size, cross-model transferability matrix.
Novelty    : Adaptive Robustness Evaluation (ARE) - repeated rounds of GAN attack -> adversarial
             retraining of the IDS -> a NEW GAN trained against the hardened IDS. Reports the
             'static' DR (old GAN traffic vs hardened IDS, as usually reported) next to the
             'adaptive' DR (fresh GAN), and the robustness gap between them.

Usage: python -u gan_robustness.py --out results --seeds 0 1 2
"""
import os, sys, json, time, argparse
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atids import (download_nslkdd, NSLKDD, MLP, set_seed, metrics, train_model, predict_proba,
                   batched_attack, pgd)

ap = argparse.ArgumentParser()
ap.add_argument('--data', default='data'); ap.add_argument('--out', default='results')
ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
ap.add_argument('--gan_epochs', type=int, default=60)
ap.add_argument('--lr', type=float, default=5e-4)
ap.add_argument('--critic_iters', type=int, default=2)
ap.add_argument('--noise', type=int, default=9)
ap.add_argument('--mlp_epochs', type=int, default=15)
ap.add_argument('--rounds', type=int, default=3, help='adaptive attack-retrain rounds')
ap.add_argument('--adapt_targets', nargs='+', default=['MLP (STD)', 'RandomForest', 'LogReg'])
args = ap.parse_args()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(os.cpu_count() or 2)
FIG = os.path.join(args.out, 'figures'); os.makedirs(FIG, exist_ok=True)
download_nslkdd(args.data); ds = NSLKDD(args.data)
CATS = ['DoS', 'Probe', 'R2L', 'U2R']
M_TR = ds.masks(ds.cat_train); M_TE = ds.masks(ds.cat_test)
te_mal = ds.y_test == 1; tr_mal = ds.y_train == 1
Xm, cm, Mm = ds.X_test[te_mal], ds.cat_test[te_mal], M_TE[te_mal]
Xtm, Mtm = ds.X_train[tr_mal], M_TR[tr_mal]
print('device', device, '| test malicious flows', len(Xm), '| train malicious flows', len(Xtm), flush=True)


# ------------------------------------------------------------------ IDS models
class Torch:
    def __init__(self, m): self.m = m
    def predict(self, X): return (predict_proba(self.m, X, device) > .5).astype(int)


class Sk:
    def __init__(self, m): self.m = m
    def predict(self, X): return self.m.predict(X).astype(int)


def train_mlp(X, y, seed, epochs, hidden=(256, 128)):
    """Standard (non-adversarial) MLP training on arbitrary arrays (used for adversarial retraining)."""
    set_seed(seed)
    m = MLP(X.shape[1], hidden).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.as_tensor(X, device=device); yt = torch.as_tensor(y, device=device)
    for _ in range(epochs):
        m.train(); perm = torch.randperm(len(Xt), device=device)
        for i in range(0, len(Xt), 512):
            idx = perm[i:i + 512]
            loss = F.cross_entropy(m(Xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m


def fit_classical(name, X, y, seed):
    sub = np.random.RandomState(seed).choice(len(X), min(30000, len(X)), replace=False)
    if name == 'LogReg': return Sk(LogisticRegression(max_iter=2000).fit(X, y))
    if name == 'DecisionTree': return Sk(DecisionTreeClassifier(random_state=seed).fit(X, y))
    if name == 'RandomForest': return Sk(RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed).fit(X, y))
    if name == 'NaiveBayes': return Sk(GaussianNB().fit(X, y))
    if name == 'LinearSVM': return Sk(LinearSVC(C=1.0, max_iter=5000).fit(X[sub], y[sub]))
    if name == 'kNN': return Sk(KNeighborsClassifier(n_neighbors=5, n_jobs=-1).fit(X[sub], y[sub]))
    raise ValueError(name)


def fit(name, X, y, seed):
    if name == 'MLP (STD)': return Torch(train_mlp(X, y, seed, args.mlp_epochs))
    return fit_classical(name, X, y, seed)


IDS_NAMES = ['LogReg', 'DecisionTree', 'RandomForest', 'NaiveBayes', 'LinearSVM', 'kNN',
             'MLP (STD)', 'MLP (PGD-AT)', 'MLP (ACAT)']


def build_ids(seed):
    out, tt = {}, {}
    for n in IDS_NAMES[:7]:
        t = time.time(); out[n] = fit(n, ds.X_train, ds.y_train, seed); tt[n] = time.time() - t
    for n, meth in [('MLP (PGD-AT)', 'PGD-AT'), ('MLP (ACAT)', 'FP-AT (no constraints)')]:
        t = time.time()
        m, _, _ = train_model(meth, ds, seed, device, eps=0.1, epochs=args.mlp_epochs, pgd_steps=5)
        out[n] = Torch(m); tt[n] = time.time() - t
    return out, tt


# ------------------------------------------------------------------ IDSGAN
class Gen(nn.Module):
    def __init__(self, d, z):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + z, d // 2), nn.ReLU(), nn.Linear(d // 2, d // 2), nn.ReLU(),
                                 nn.Linear(d // 2, d // 2), nn.ReLU(), nn.Linear(d // 2, d), nn.Tanh())
        with torch.no_grad():                       # start close to the original flow (small residual)
            self.net[-2].weight.mul_(0.01); self.net[-2].bias.zero_()
    def forward(self, x, z): return self.net(torch.cat([x, z], 1))


def adv(G, x, m, noise):
    """Residual IDSGAN generator: bounded change added to the mutable, non-functional features only."""
    return (x + m * G(x, noise)).clamp(0, 1)


class Critic(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d * 2), nn.LeakyReLU(.2), nn.Linear(d * 2, d), nn.LeakyReLU(.2),
                                 nn.Linear(d, d // 2), nn.LeakyReLU(.2), nn.Linear(d // 2, 1))
    def forward(self, x): return self.net(x)


def apply_g(G, X, M, seed, bs=4096):
    torch.manual_seed(seed); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.as_tensor(X[i:i + bs], device=device); m = torch.as_tensor(M[i:i + bs], device=device)
            out.append(adv(G, x, m, torch.rand(len(x), args.noise, device=device)).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def idsgan(ids, seed):
    """Train an IDSGAN generator against black-box 'ids' (labels only). Returns (G, seconds)."""
    set_seed(seed); t0 = time.time()
    G, D = Gen(ds.d, args.noise).to(device), Critic(ds.d).to(device)
    oG = torch.optim.RMSprop(G.parameters(), lr=args.lr); oD = torch.optim.RMSprop(D.parameters(), lr=args.lr)
    Xt = torch.as_tensor(ds.X_train, device=device); Mt = torch.as_tensor(M_TR, device=device)
    mal = np.where(tr_mal)[0]; nor = np.where(~tr_mal)[0]
    for ep in range(args.gan_epochs):
        rng = np.random.RandomState(seed * 1000 + ep)
        mb = rng.permutation(mal)[:4096]
        for i in range(0, len(mb), 256):
            xi, mi = Xt[mb[i:i + 256]], Mt[mb[i:i + 256]]
            for _ in range(args.critic_iters):
                xa = adv(G, xi, mi, torch.rand(len(xi), args.noise, device=device)).detach()
                xn = Xt[rng.choice(nor, len(xi))]
                batch = torch.cat([xn, xa])
                lab = torch.as_tensor(ids.predict(batch.cpu().numpy()), device=device)
                s = D(batch).squeeze(1)
                if (lab == 1).any() and (lab == 0).any():
                    lossD = s[lab == 1].mean() - s[lab == 0].mean()     # critic: high score = "IDS says normal"
                    oD.zero_grad(); lossD.backward(); oD.step()
                    for p in D.parameters(): p.data.clamp_(-0.01, 0.01)
            xa = adv(G, xi, mi, torch.rand(len(xi), args.noise, device=device))
            lossG = -D(xa).mean()                                         # generator: look "normal" to the critic
            oG.zero_grad(); lossG.backward(); oG.step()
    G.eval(); return G, time.time() - t0


def dr(model, X): return float(model.predict(X).mean())


def cat_dr(model, X):
    p = model.predict(X); return {c: float(p[cm == c].mean()) for c in CATS}


# ------------------------------------------------------------------ experiment
rows, trans_rows, adapt_rows, T0 = [], [], [], time.time()
rand_rng = np.random.RandomState(123)
X_rand = ((1 - Mm) * Xm + Mm * rand_rng.rand(*Xm.shape)).astype(np.float32)
for seed in args.seeds:
    print(f'\n================ seed {seed} ================', flush=True)
    ids, train_t = build_ids(seed)
    # gradient-based black-box baseline: FP-PGD crafted on an independent surrogate MLP, transferred
    sur = train_mlp(ds.X_train, ds.y_train, 1000 + seed, args.mlp_epochs, hidden=(512, 256))
    X_pgd = batched_attack(sur, Xm, np.ones(len(Xm), dtype=np.int64), pgd, device, M=Mm, eps=0.2, steps=20)
    gens, X_gan = {}, {}
    for name in IDS_NAMES:
        model = ids[name]
        clean = metrics(ds.y_test, model.predict(ds.X_test))
        G, gt = idsgan(model, seed); gens[name] = G
        Xa = apply_g(G, Xm, Mm, seed); X_gan[name] = Xa
        d0, dg, drn, dp = dr(model, Xm), dr(model, Xa), dr(model, X_rand), dr(model, X_pgd)
        r = {'seed': seed, 'ids': name, 'clean_acc': clean['accuracy'], 'clean_FAR': clean['FAR'],
             'DR_orig': d0, 'DR_idsgan': dg, 'DR_random': drn, 'DR_pgd_transfer': dp,
             'EIR_idsgan': 1 - dg / max(d0, 1e-9), 'EIR_random': 1 - drn / max(d0, 1e-9),
             'EIR_pgd_transfer': 1 - dp / max(d0, 1e-9),
             'pert_L1_idsgan': float(np.abs(Xa - Xm).sum(1).mean()), 'pert_L1_random': float(np.abs(X_rand - Xm).sum(1).mean()),
             'pert_L1_pgd': float(np.abs(X_pgd - Xm).sum(1).mean()),
             'gan_time_s': gt, 'ids_train_time_s': train_t[name]}
        c0, cg = cat_dr(model, Xm), cat_dr(model, Xa)
        for c in CATS: r['DR_orig_' + c], r['DR_idsgan_' + c] = c0[c], cg[c]
        rows.append(r)
        print(f'{name:14s} clean acc {clean["accuracy"]:.3f} | DR {d0:.3f} -> IDSGAN {dg:.3f} (EIR {r["EIR_idsgan"]:.3f}) '
              f'| random {drn:.3f} | PGD-transfer {dp:.3f} | GAN {gt:.0f}s | {time.time()-T0:.0f}s', flush=True)
    for g in IDS_NAMES:
        for t in IDS_NAMES:
            d0 = dr(ids[t], Xm)
            trans_rows.append({'seed': seed, 'gan_trained_on': g, 'evaluated_on': t,
                               'EIR': 1 - dr(ids[t], X_gan[g]) / max(d0, 1e-9)})
    pd.DataFrame(rows).to_csv(os.path.join(args.out, 'raw_attack_results.csv'), index=False)
    pd.DataFrame(trans_rows).to_csv(os.path.join(args.out, 'raw_transfer.csv'), index=False)

    # ---------------- Adaptive Robustness Evaluation (novel protocol) ----------------
    for name in args.adapt_targets:
        model, G, aug = ids[name], gens[name], []
        prev_test = X_gan[name]
        for rnd in range(args.rounds + 1):
            if rnd > 0:
                aug.append(apply_g(G, Xtm, Mtm, seed + 7 * rnd))           # GAN traffic on TRAIN malicious flows
                Xa_tr = np.concatenate([ds.X_train] + aug); ya_tr = np.concatenate([ds.y_train] + [np.ones(len(a), np.int64) for a in aug])
                model = fit(name, Xa_tr, ya_tr, seed)                       # adversarial retraining (hardened IDS)
                static = dr(model, prev_test)                                # old GAN traffic vs hardened IDS
                G, _ = idsgan(model, seed + 100 * rnd)                       # adaptive attacker: new GAN
                prev_test = apply_g(G, Xm, Mm, seed + 100 * rnd)
            else:
                static = dr(model, prev_test)
            clean = metrics(ds.y_test, model.predict(ds.X_test))
            adaptive = dr(model, prev_test)
            adapt_rows.append({'seed': seed, 'ids': name, 'round': rnd, 'clean_acc': clean['accuracy'],
                               'clean_FAR': clean['FAR'], 'DR_orig': dr(model, Xm),
                               'DR_static': static, 'DR_adaptive': adaptive, 'gap': static - adaptive})
            print(f'  ARE {name:12s} round {rnd}: clean acc {clean["accuracy"]:.3f} | DR static {static:.3f} '
                  f'| DR adaptive {adaptive:.3f} | gap {static-adaptive:+.3f} | {time.time()-T0:.0f}s', flush=True)
        pd.DataFrame(adapt_rows).to_csv(os.path.join(args.out, 'raw_adaptive.csv'), index=False)

# ------------------------------------------------------------------ summaries
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = pd.DataFrame(rows); T = pd.DataFrame(trans_rows); A = pd.DataFrame(adapt_rows)
num = [c for c in R.columns if c not in ('seed', 'ids')]
S = R.groupby('ids')[num].agg(['mean', 'std']).reindex(IDS_NAMES)
S.columns = [f'{a}_{b}' for a, b in S.columns]; S.to_csv(os.path.join(args.out, 'summary_attacks.csv'))
f = lambda m, s: f'{100*m:.2f} ± {100*(0 if pd.isna(s) else s):.2f}'
t1 = pd.DataFrame({c: [f(S.loc[i, c + '_mean'], S.loc[i, c + '_std']) for i in IDS_NAMES]
                   for c in ['clean_acc', 'DR_orig', 'DR_random', 'DR_pgd_transfer', 'DR_idsgan', 'EIR_idsgan']}, index=IDS_NAMES)
cat = pd.DataFrame({c: [f'{100*S.loc[i,"DR_orig_"+c+"_mean"]:.1f} -> {100*S.loc[i,"DR_idsgan_"+c+"_mean"]:.1f}' for i in IDS_NAMES] for c in CATS}, index=IDS_NAMES)
TM = T.groupby(['gan_trained_on', 'evaluated_on']).EIR.mean().unstack().reindex(index=IDS_NAMES, columns=IDS_NAMES)
TM.to_csv(os.path.join(args.out, 'transfer_matrix_EIR.csv'))
AS = A.groupby(['ids', 'round'])[['clean_acc', 'clean_FAR', 'DR_orig', 'DR_static', 'DR_adaptive', 'gap']].agg(['mean', 'std'])
AS.columns = [f'{a}_{b}' for a, b in AS.columns]; AS = AS.reset_index(); AS.to_csv(os.path.join(args.out, 'summary_adaptive.csv'), index=False)
pert = pd.DataFrame({c: [f'{S.loc[i, c + "_mean"]:.3f}' for i in IDS_NAMES] for c in ['pert_L1_idsgan', 'pert_L1_random', 'pert_L1_pgd', 'gan_time_s', 'ids_train_time_s']}, index=IDS_NAMES)
md = ['## Table 1 - Detection rate of malicious KDDTest+ flows before/after attack (%, mean ± std over seeds)', t1.to_markdown(),
      '## Table 2 - Per-category DR, original -> IDSGAN (%)', cat.to_markdown(),
      '## Table 3 - Transferability: EIR (%) of IDSGAN traffic trained on row model, evaluated on column model', (100 * TM).round(1).to_markdown(),
      '## Table 4 - Adaptive Robustness Evaluation (static vs adaptive DR per round, %)', AS.round(4).to_markdown(index=False),
      '## Table 5 - Perturbation size (mean L1 over features) and costs (s)', pert.to_markdown()]
open(os.path.join(args.out, 'results_tables.md'), 'w').write('\n\n'.join(md)); print('\n' + '\n\n'.join(md))

plt.rcParams.update({'font.size': 10, 'figure.dpi': 140})
x = np.arange(len(IDS_NAMES)); w = 0.2
fig, ax = plt.subplots(figsize=(10, 4))
for k, (c, lab, col) in enumerate([('DR_orig', 'Original', '#555555'), ('DR_random', 'Random', '#aaaaaa'),
                                   ('DR_pgd_transfer', 'FP-PGD transfer', '#e08a2c'), ('DR_idsgan', 'IDSGAN', '#c00000')]):
    ax.bar(x + (k - 1.5) * w, 100 * S[c + '_mean'], w, yerr=100 * S[c + '_std'].fillna(0), label=lab, color=col, capsize=2)
ax.set_xticks(x); ax.set_xticklabels(IDS_NAMES, rotation=25, ha='right'); ax.set_ylabel('Detection rate (%)')
ax.set_title('Detection of malicious flows under generated adversarial traffic'); ax.legend(ncol=4, fontsize=8); ax.grid(axis='y', alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_dr_by_attack.png')); plt.close(fig)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(100 * TM.values, cmap='Reds', vmin=0, vmax=100)
ax.set_xticks(range(len(IDS_NAMES))); ax.set_xticklabels(IDS_NAMES, rotation=45, ha='right', fontsize=8)
ax.set_yticks(range(len(IDS_NAMES))); ax.set_yticklabels(IDS_NAMES, fontsize=8)
for i in range(len(IDS_NAMES)):
    for j in range(len(IDS_NAMES)):
        ax.text(j, i, f'{100*TM.values[i,j]:.0f}', ha='center', va='center', fontsize=7)
ax.set_xlabel('evaluated on'); ax.set_ylabel('IDSGAN trained against'); ax.set_title('Transferability (EIR %)')
fig.colorbar(im, ax=ax, fraction=.046); fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_transfer_matrix.png')); plt.close(fig)
fig, axs = plt.subplots(1, len(args.adapt_targets), figsize=(4 * len(args.adapt_targets), 3.6), sharey=True)
for ax, n in zip(np.atleast_1d(axs), args.adapt_targets):
    a = AS[AS.ids == n]
    ax.plot(a['round'], 100 * a.DR_static_mean, 'o--', color='#888888', label='static (old GAN traffic)')
    ax.plot(a['round'], 100 * a.DR_adaptive_mean, 'o-', color='#c00000', lw=2, label='adaptive (new GAN)')
    ax.plot(a['round'], 100 * a.clean_acc_mean, 's:', color='#333333', label='clean accuracy')
    ax.set_title(n); ax.set_xlabel('retraining round'); ax.grid(alpha=.3)
np.atleast_1d(axs)[0].set_ylabel('%'); np.atleast_1d(axs)[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_adaptive_rounds.png')); plt.close(fig)
json.dump({'args': vars(args), 'device': device, 'runtime_s': time.time() - T0}, open(os.path.join(args.out, 'summary.json'), 'w'), indent=1)
print('DONE in %.0f s' % (time.time() - T0))
