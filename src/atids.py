"""
atids.py - Adversarial Training for Robust Intrusion Detection (NSL-KDD)

Core library used by run_experiments.py:
  * NSL-KDD loading / preprocessing (one-hot + log1p + min-max to [0,1])
  * Feature-group definitions and functionality-preserving perturbation masks
    (functional feature groups per attack class follow IDSGAN, Lin et al.)
  * MLP intrusion detector (PyTorch)
  * Attacks: FGSM, PGD (L-inf, optional per-sample feature mask), TRADES inner max
  * Training strategies: STD, FGSM-AT (fast AT), PGD-AT (Madry), TRADES,
    FP-AT (proposed) and its ablations
  * Metrics: accuracy, precision, recall/DR, F1, FAR, ROC-AUC, evasion rate

Reference implementations consulted (credited in README):
  - Trusted-AI/adversarial-robustness-toolbox (FGSM / PGD reference, used for cross-check)
  - yaodongyu/TRADES (TRADES loss)
  - locuslab/fast_adversarial (FGSM-AT with random init)
  - IDSGAN (Lin et al.) functional-feature definition for NSL-KDD
"""
import os, time, random, urllib.request
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

# --------------------------------------------------------------------------
# 1. Dataset definition
# --------------------------------------------------------------------------
FEATURES = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent',
    'hot', 'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell',
    'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
    'num_access_files', 'num_outbound_cmds', 'is_host_login', 'is_guest_login',
    'count', 'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate',
    'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate',
    'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate',
    'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
    'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate']
COLS = FEATURES + ['label', 'difficulty']
CATEGORICAL = ['protocol_type', 'service', 'flag']
BINARY = ['land', 'logged_in', 'root_shell', 'su_attempted',
          'is_host_login', 'is_guest_login']

INTRINSIC = FEATURES[0:9]
CONTENT = FEATURES[9:22]
TIME_BASED = FEATURES[22:31]
HOST_BASED = FEATURES[31:41]

# Functional (attack-preserving) features per class, as in IDSGAN.
# These must NOT be modified by an attacker, otherwise the attack breaks.
FUNCTIONAL = {
    'DoS':   INTRINSIC + TIME_BASED,
    'Probe': INTRINSIC + TIME_BASED + HOST_BASED,
    'R2L':   INTRINSIC + CONTENT,
    'U2R':   INTRINSIC + CONTENT,
}

ATTACK_MAP = {}
for a in ['back', 'land', 'neptune', 'pod', 'smurf', 'teardrop', 'apache2',
          'udpstorm', 'processtable', 'worm', 'mailbomb']:
    ATTACK_MAP[a] = 'DoS'
for a in ['satan', 'ipsweep', 'nmap', 'portsweep', 'mscan', 'saint']:
    ATTACK_MAP[a] = 'Probe'
for a in ['guess_passwd', 'ftp_write', 'imap', 'phf', 'multihop', 'warezmaster',
          'warezclient', 'spy', 'xlock', 'xsnoop', 'snmpguess', 'snmpgetattack',
          'httptunnel', 'sendmail', 'named']:
    ATTACK_MAP[a] = 'R2L'
for a in ['buffer_overflow', 'loadmodule', 'rootkit', 'perl', 'sqlattack',
          'xterm', 'ps']:
    ATTACK_MAP[a] = 'U2R'

URLS = {
    'KDDTrain+.txt': [
        'https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt',
        'https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTrain%2B.txt'],
    'KDDTest+.txt': [
        'https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt',
        'https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTest%2B.txt'],
}


def download_nslkdd(root='data'):
    os.makedirs(root, exist_ok=True)
    for fname, urls in URLS.items():
        path = os.path.join(root, fname)
        if os.path.exists(path) and os.path.getsize(path) > 1e6:
            continue
        for u in urls:
            try:
                urllib.request.urlretrieve(u, path)
                if os.path.getsize(path) > 1e6:
                    print('downloaded', fname, 'from', u)
                    break
            except Exception as e:  # try next mirror
                print('mirror failed:', u, e)
        else:
            raise RuntimeError('Could not download ' + fname)
    return root


class NSLKDD:
    """Preprocessed NSL-KDD with feature metadata and perturbation masks."""

    def __init__(self, root='data'):
        tr = pd.read_csv(os.path.join(root, 'KDDTrain+.txt'), header=None, names=COLS)
        te = pd.read_csv(os.path.join(root, 'KDDTest+.txt'), header=None, names=COLS)
        for df in (tr, te):
            df['category'] = df['label'].map(
                lambda l: 'Normal' if l == 'normal' else ATTACK_MAP.get(l, 'Unknown'))
        self.raw_train, self.raw_test = tr, te
        numeric = [f for f in FEATURES if f not in CATEGORICAL]

        # log1p on non-negative numeric features to tame heavy tails, then min-max (fit on train)
        def num_block(df):
            return np.log1p(df[numeric].astype(float).clip(lower=0).values)
        ntr, nte = num_block(tr), num_block(te)
        lo, hi = ntr.min(0), ntr.max(0)
        rng = np.where(hi - lo > 0, hi - lo, 1.0)
        ntr = (ntr - lo) / rng
        nte = np.clip((nte - lo) / rng, 0, 1)

        # one-hot with vocabulary from train+test (protocol/service/flag are a fixed vocabulary)
        both = pd.concat([tr[CATEGORICAL], te[CATEGORICAL]], axis=0)
        oh = pd.get_dummies(both.astype(str), prefix_sep='=').astype(np.float32)
        ohtr, ohte = oh.iloc[:len(tr)].values, oh.iloc[len(tr):].values

        self.X_train = np.hstack([ntr, ohtr]).astype(np.float32)
        self.X_test = np.hstack([nte, ohte]).astype(np.float32)
        self.y_train = (tr['label'] != 'normal').astype(np.int64).values
        self.y_test = (te['label'] != 'normal').astype(np.int64).values
        self.cat_train = tr['category'].values
        self.cat_test = te['category'].values
        self.feature_names = numeric + list(oh.columns)
        # base (original) feature each encoded column belongs to
        self.base_of = numeric + [c.split('=')[0] for c in oh.columns]
        self.d = self.X_train.shape[1]

        # global mutability: continuous numeric features only (no one-hot, no binary flags)
        self.mutable = np.array([(b not in CATEGORICAL) and (b not in BINARY)
                                 for b in self.base_of], dtype=np.float32)
        self.class_mask = {}
        for c, func in FUNCTIONAL.items():
            m = self.mutable.copy()
            for j, b in enumerate(self.base_of):
                if b in func:
                    m[j] = 0.0
            self.class_mask[c] = m

    def masks(self, cats):
        """Per-sample functionality-preserving mask: normal rows -> 0 (attacker does
        not perturb benign traffic), attack rows -> mutable non-functional features."""
        M = np.zeros((len(cats), self.d), dtype=np.float32)
        for c, m in self.class_mask.items():
            M[cats == c] = m
        return M

    def summary(self):
        s = {'n_train': len(self.y_train), 'n_test': len(self.y_test), 'n_features': self.d,
             'train_attack_frac': float(self.y_train.mean()),
             'test_attack_frac': float(self.y_test.mean()),
             'n_globally_mutable': int(self.mutable.sum())}
        for c, m in self.class_mask.items():
            s['mutable_' + c] = int(m.sum())
        s['train_counts'] = pd.Series(self.cat_train).value_counts().to_dict()
        s['test_counts'] = pd.Series(self.cat_test).value_counts().to_dict()
        return s


# --------------------------------------------------------------------------
# 2. Model
# --------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, d, hidden=(256, 128), p=0.2, n_out=2):
        super().__init__()
        layers, prev = [], d
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(p)]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# --------------------------------------------------------------------------
# 3. Attacks (L-inf, inputs in [0,1], optional per-sample mask)
# --------------------------------------------------------------------------
def _project(x, delta, eps, mask):
    if mask is not None:
        delta = delta * mask
    delta = delta.clamp(-eps, eps)
    return (x + delta).clamp(0, 1) - x


def fgsm(model, x, y, eps, mask=None):
    was = model.training; model.eval()
    x0 = x.clone().detach().requires_grad_(True)
    loss = F.cross_entropy(model(x0), y)
    g, = torch.autograd.grad(loss, x0)
    delta = _project(x, eps * g.sign(), eps, mask)
    model.train(was)
    return (x + delta).detach()


def pgd(model, x, y, eps, steps=10, alpha=None, mask=None, rand_init=True, restarts=1):
    """Untargeted L-inf PGD (Madry et al.). With restarts, keeps per-sample worst case."""
    was = model.training; model.eval()
    alpha = alpha if alpha is not None else 2.5 * eps / steps
    best = x.clone().detach()
    fooled = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    for r in range(restarts):
        if rand_init:
            delta = (torch.rand_like(x) * 2 - 1) * eps
        else:
            delta = torch.zeros_like(x)
        delta = _project(x, delta, eps, mask)
        for _ in range(steps):
            delta.requires_grad_(True)
            loss = F.cross_entropy(model(x + delta), y)
            g, = torch.autograd.grad(loss, delta)
            delta = _project(x, delta.detach() + alpha * g.sign(), eps, mask)
        xa = (x + delta).detach()
        with torch.no_grad():
            wrong = model(xa).argmax(1) != y
        upd = wrong & ~fooled if r > 0 else torch.ones_like(fooled)
        best[upd] = xa[upd]
        fooled |= wrong
    model.train(was)
    return best


def batched_attack(model, X, y, fn, device, bs=4096, M=None, **kw):
    out = []
    for i in range(0, len(X), bs):
        xb = torch.as_tensor(X[i:i + bs], device=device)
        yb = torch.as_tensor(y[i:i + bs], device=device)
        mb = None if M is None else torch.as_tensor(M[i:i + bs], device=device)
        out.append(fn(model, xb, yb, mask=mb, **kw).cpu().numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------
# 4. Training strategies
# --------------------------------------------------------------------------
METHODS = ['STD', 'FGSM-AT', 'PGD-AT', 'TRADES', 'FP-AT',
           'FP-AT (no curriculum)', 'FP-AT (no constraints)']


def train_model(method, ds, seed, device, eps=0.1, epochs=20, bs=512, lr=1e-3,
                pgd_steps=7, trades_beta=6.0, curriculum_frac=0.5, hidden=(256, 128),
                log=print):
    set_seed(seed)
    model = MLP(ds.d, hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    Xtr = torch.as_tensor(ds.X_train, device=device)
    ytr = torch.as_tensor(ds.y_train, device=device)
    Mfp = torch.as_tensor(ds.masks(ds.cat_train), device=device)            # constrained
    Mmal = (ytr == 1).float().unsqueeze(1).expand(-1, ds.d).contiguous()     # malicious-only, unconstrained
    n = len(Xtr)
    history = []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        tot, nb = 0.0, 0
        # curriculum: linear eps ramp over the first 'curriculum_frac' of training
        if method == 'FP-AT' or method == 'FP-AT (no constraints)':
            e_t = eps * min(1.0, (ep + 1) / max(1, int(curriculum_frac * epochs)))
        else:
            e_t = eps
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            x, y = Xtr[idx], ytr[idx]
            if method == 'STD':
                loss = F.cross_entropy(model(x), y)
            elif method == 'FGSM-AT':   # Wong et al. 2020 fast AT (random init, step 1.25 eps)
                xa = pgd(model, x, y, eps, steps=1, alpha=1.25 * eps, rand_init=True)
                loss = F.cross_entropy(model(xa), y)
            elif method == 'PGD-AT':    # Madry et al. 2018
                xa = pgd(model, x, y, eps, steps=pgd_steps, alpha=2.5 * eps / pgd_steps)
                loss = F.cross_entropy(model(xa), y)
            elif method == 'TRADES':    # Zhang et al. 2019
                model.eval()
                with torch.no_grad():
                    p_nat = F.softmax(model(x), 1)
                xa = (x + 0.001 * torch.randn_like(x)).clamp(0, 1)
                for _ in range(pgd_steps):
                    xa.requires_grad_(True)
                    kl = F.kl_div(F.log_softmax(model(xa), 1), p_nat, reduction='sum')
                    g, = torch.autograd.grad(kl, xa)
                    xa = xa.detach() + (2.5 * eps / pgd_steps) * g.sign()
                    xa = torch.min(torch.max(xa, x - eps), x + eps).clamp(0, 1)
                model.train()
                logits = model(x)
                loss = F.cross_entropy(logits, y) + trades_beta * F.kl_div(
                    F.log_softmax(model(xa.detach()), 1), F.softmax(logits, 1),
                    reduction='batchmean')
            elif method.startswith('FP-AT'):
                M = Mmal[idx] if method == 'FP-AT (no constraints)' else Mfp[idx]
                xa = pgd(model, x, y, e_t, steps=pgd_steps, alpha=2.5 * e_t / pgd_steps, mask=M)
                # clean + functionality-preserving adversarial (benign rows unchanged in xa)
                loss = 0.5 * F.cross_entropy(model(x), y) + 0.5 * F.cross_entropy(model(xa), y)
            else:
                raise ValueError(method)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        history.append(tot / nb)
    train_time = time.time() - t0
    model.eval()
    return model, history, train_time


# --------------------------------------------------------------------------
# 5. Metrics
# --------------------------------------------------------------------------
@torch.no_grad()
def predict_proba(model, X, device, bs=8192):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        out.append(F.softmax(model(torch.as_tensor(X[i:i + bs], device=device)), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def metrics(y, p, prob=None):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    m = {'accuracy': accuracy_score(y, p),
         'precision': precision_score(y, p, zero_division=0),
         'recall_DR': recall_score(y, p, zero_division=0),
         'f1': f1_score(y, p, zero_division=0),
         'FAR': fp / max(1, fp + tn),
         'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}
    if prob is not None and len(np.unique(y)) > 1:
        m['roc_auc'] = roc_auc_score(y, prob)
    return m


def mcnemar(y, p1, p2):
    """McNemar test (continuity-corrected) on correctness of two classifiers."""
    from scipy.stats import chi2
    c1, c2 = (p1 == y), (p2 == y)
    b = int(np.sum(c1 & ~c2)); c = int(np.sum(~c1 & c2))
    if b + c == 0:
        return b, c, 0.0, 1.0
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return b, c, float(stat), float(chi2.sf(stat, 1))
