gc.collect()
if torch.cuda.is_available(): torch.cuda.empty_cache()

# ---------------- CONFIG ----------------
SEED, L, BS = 42, 50, 4096
EPOCHS, PATIENCE, LR, WD = 8, 2, 5e-4, 1e-5
D_MODEL, HEADS, LAYERS, DROP = 64, 4, 2, 0.2
OUT = '/kaggle/working/exp4'
os.makedirs(OUT, exist_ok=True)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
use_amp = dev.type == 'cuda'
print('Device:', dev)

D = os.path.dirname(glob.glob('/kaggle/input/**/train.parquet', recursive=True)[0]) + '/'

# ---------------- DATA ----------------
def pad_seq(col, L=L):
    arr = col.combine_chunks()
    off = arr.offsets.to_numpy().astype(np.int64)
    val = arr.values.to_numpy().astype(np.int64)
    start, end = off[:-1], off[1:]
    mat = np.zeros((len(start), L), dtype=np.int32)
    for j in range(L):
        idx = end - 1 - j
        ok = idx >= start
        mat[:, L - 1 - j] = np.where(ok, val[np.clip(idx, 0, len(val) - 1)], 0)
    return mat

def load(name, has_label=True):
    t = pq.read_table(D + name + '.parquet')
    out = dict(seq=torch.from_numpy(pad_seq(t['hist_seq'])),
               tgt=torch.from_numpy(t['item_id'].to_numpy().astype(np.int32)),
               lk=torch.from_numpy(t['likes_level'].to_numpy().astype(np.int32)),
               vw=torch.from_numpy(t['views_level'].to_numpy().astype(np.int32)))
    if has_label:
        out['y'] = torch.from_numpy(t['label'].to_numpy().astype(np.float32))
    else:
        out['ID'] = t['ID'].to_numpy() if 'ID' in t.column_names else np.arange(t.num_rows)
    return out

print('Loading data...')
tr, va, te = load('train'), load('valid'), load('test_unlabeled', False)
print('Train', len(tr['tgt']), '| Valid', len(va['tgt']), '| Test', len(te['tgt']))

# ---------------- EMBEDDINGS (fournis + BERT/CLIP -> PCA) ----------------
info = pd.read_parquet(D + 'item_info.parquet').sort_values('item_id')
emb1 = np.stack(info['item_emb_d128'].values).astype(np.float32)
n_items = len(info)

raw = pq.read_table(D + 'item_raw_feature.parquet',
                    columns=['item_id', 'txt_emb_BERT', 'img_emb_CLIPRN50'])
ids = raw['item_id'].to_numpy()
bert = raw['txt_emb_BERT'].combine_chunks().values.to_numpy().reshape(-1, 768)
clip = raw['img_emb_CLIPRN50'].combine_chunks().values.to_numpy().reshape(-1, 1024)

def zs(x): return (x - x.mean(0)) / (x.std(0) + 1e-6)
X = np.concatenate([zs(bert), zs(clip)], axis=1)
Z = PCA(n_components=128, random_state=0).fit_transform(X).astype(np.float32)
Z = Z / Z.std()
emb2 = np.zeros((n_items, 128), dtype=np.float32)
emb2[ids] = Z
emb = np.concatenate([emb1, emb2], axis=1)
print('Embeddings:', emb.shape)
del raw, bert, clip, X, Z; gc.collect()

mx = max(int(d[k].max()) for d in (tr, va, te) for k in ('seq', 'tgt'))
assert mx < n_items, 'item_id hors limites'

# ---------------- MODEL ----------------
class Cross(nn.Module):                       # DCNv2
    def __init__(s, dim, n=3):
        super().__init__()
        s.ws = nn.ModuleList([nn.Linear(dim, dim) for _ in range(n)])
    def forward(s, x0):
        x = x0
        for w in s.ws: x = x0 * w(x) + x
        return x

class Net(nn.Module):
    def __init__(s, emb, n_items, d=D_MODEL):
        super().__init__()
        s.mm = nn.Embedding.from_pretrained(torch.tensor(emb), freeze=True)
        s.proj = nn.Sequential(nn.Linear(emb.shape[1], d), nn.LayerNorm(d))
        s.id = nn.Embedding(n_items, d, padding_idx=0)
        s.pos = nn.Embedding(L, d)
        layer = nn.TransformerEncoderLayer(d, HEADS, dim_feedforward=2 * d, dropout=DROP,
                                           batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)
        s.lk = nn.Embedding(16, 16)
        s.vw = nn.Embedding(16, 16)
        s.att = nn.Sequential(nn.Linear(4 * d, 64), nn.ReLU(), nn.Linear(64, 1))
        dim = 4 * d + 32
        s.cross = Cross(dim, 3)
        s.mlp = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Dropout(DROP),
                              nn.Linear(256, 128), nn.ReLU())
        s.out = nn.Linear(dim + 128, 1)

    def item(s, x): return s.id(x) + s.proj(s.mm(x))

    def forward(s, seq, tgt, lk, vw):
        pad = seq == 0
        allpad = pad.all(1)
        pad[:, -1] = pad[:, -1] & ~allpad            # évite les lignes entièrement masquées
        h = s.item(seq) + s.pos.weight.unsqueeze(0)
        h = s.enc(h, src_key_padding_mask=pad)
        t = s.item(tgt)
        te_ = t.unsqueeze(1).expand_as(h)
        a = s.att(torch.cat([h, te_, h - te_, h * te_], -1)).squeeze(-1)
        w = torch.softmax(a.float().masked_fill(pad, -1e4), 1).to(h.dtype)
        u_att = (w.unsqueeze(-1) * h).sum(1)
        m = (~pad).unsqueeze(-1).to(h.dtype)
        u_mean = (h * m).sum(1) / (m.sum(1) + 1e-6)
        x = torch.cat([u_att, u_mean, t, u_att * t, s.lk(lk), s.vw(vw)], -1)
        return s.out(torch.cat([s.cross(x), s.mlp(x)], -1)).squeeze(-1)

def batch(d, idx):
    return [d[k][idx].to(dev).long() for k in ('seq', 'tgt', 'lk', 'vw')]

@torch.no_grad()
def predict(model, d, bs=8192):
    model.eval(); out = []
    for i in range(0, len(d['tgt']), bs):
        idx = torch.arange(i, min(i + bs, len(d['tgt'])))
        with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
            lg = model(*batch(d, idx))
        out.append(torch.sigmoid(lg.float()).cpu())
    return torch.cat(out).numpy()

# ---------------- TRAIN ----------------
model = Net(emb, n_items).to(dev)
print('Parameters:', sum(p.numel() for p in model.parameters()))
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR * 0.1)
scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
lossf = nn.BCEWithLogitsLoss()

N = len(tr['tgt'])
best, wait, best_v, best_t = 0.0, 0, None, None
for ep in range(EPOCHS):
    t0 = time.time(); model.train()
    perm = torch.randperm(N)
    tot, nb = 0.0, 0
    for i in range(0, N, BS):
        idx = perm[i:i + BS]
        x = batch(tr, idx); y = tr['y'][idx].to(dev)
        with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
            loss = lossf(model(*x).float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt); scaler.update()
        tot += loss.item(); nb += 1
    sched.step()
    vp = predict(model, va)
    auc = roc_auc_score(va['y'].numpy(), vp)
    print(f'epoch {ep+1}/{EPOCHS} | loss {tot/nb:.5f} | valid AUC {auc:.5f} | {time.time()-t0:.0f}s')
    if auc > best:
        best, wait, best_v, best_t = auc, 0, vp, predict(model, te)
        print('  -> nouveau meilleur modèle')
    else:
        wait += 1
        if wait >= PATIENCE:
            print('Early stopping'); break

# ---------------- SAVE ----------------
np.save(OUT + '/valid_pred.npy', best_v)
np.save(OUT + '/test_pred.npy', best_t)
sub = pd.DataFrame({'ID': te['ID'], 'Task1&2': best_t})
assert len(sub) == len(te['tgt']) and sub['ID'].is_unique
assert np.isfinite(sub['Task1&2']).all() and sub['Task1&2'].between(0, 1).all()
sub.to_csv(OUT + '/predictioin.csv', index=False)
with zipfile.ZipFile(OUT + '/prediction.zip', 'w', compression=zipfile.ZIP_DEFLATED) as z:
    z.write(OUT + '/predictioin.csv', arcname='predictioin.csv')
print('\nBEST valid AUC:', best, '| rows:', len(sub))
print('Fichier à soumettre :', OUT + '/prediction.zip')

import os, time, zipfile
import numpy as np, pandas as pd
import torch, torch.nn as nn
from sklearn.metrics import roc_auc_score

OUT = '/kaggle/working/exp5'
os.makedirs(OUT, exist_ok=True)
BS, LR, WD, EPOCHS, PATIENCE = 4096, 1e-3, 1e-5, 6, 2
N = len(tr['tgt'])

class DIN(nn.Module):
    def __init__(s, E, n_items, use_id=True, d=64):
        super().__init__()
        s.use_id = use_id
        s.mm = nn.Embedding.from_pretrained(torch.tensor(E), freeze=True)
        s.proj = nn.Linear(E.shape[1], d)
        if use_id: s.id = nn.Embedding(n_items, d, padding_idx=0)
        s.lk = nn.Embedding(16, 16)
        s.vw = nn.Embedding(16, 16)
        s.att = nn.Sequential(nn.Linear(4 * d, 64), nn.ReLU(), nn.Linear(64, 1))
        s.mlp = nn.Sequential(nn.Linear(2 * d + 32, 256), nn.ReLU(), nn.Dropout(0.2),
                              nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1))
    def item(s, x):
        z = s.proj(s.mm(x))
        return z + s.id(x) if s.use_id else z
    def forward(s, seq, tgt, lk, vw):
        h, t = s.item(seq), s.item(tgt)
        te_ = t.unsqueeze(1).expand_as(h)
        a = s.att(torch.cat([h, te_, h - te_, h * te_], -1)).squeeze(-1)
        a = a.masked_fill(seq == 0, -1e9)
        u = (torch.softmax(a, 1).unsqueeze(-1) * h).sum(1)
        return s.mlp(torch.cat([u, t, s.lk(lk), s.vw(vw)], -1)).squeeze(-1)

@torch.no_grad()
def predict2(model, d, bs=8192):
    model.eval(); out = []
    for i in range(0, len(d['tgt']), bs):
        idx = torch.arange(i, min(i + bs, len(d['tgt'])))
        out.append(torch.sigmoid(model(*batch(d, idx))).cpu())
    return torch.cat(out).numpy()

def run(name, E, use_id, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    model = DIN(E, n_items, use_id).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    lossf = nn.BCEWithLogitsLoss()
    best, wait, bv, bt = 0.0, 0, None, None
    for ep in range(EPOCHS):
        t0 = time.time(); model.train()
        perm = torch.randperm(N)
        for i in range(0, N, BS):
            idx = perm[i:i + BS]
            loss = lossf(model(*batch(tr, idx)), tr['y'][idx].to(dev))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        vp = predict2(model, va)
        auc = roc_auc_score(va['y'].numpy(), vp)
        print(f'[{name}] epoch {ep+1}/{EPOCHS} | valid AUC {auc:.5f} | {time.time()-t0:.0f}s')
        if auc > best:
            best, wait, bv, bt = auc, 0, vp, predict2(model, te)
        else:
            wait += 1
            if wait >= PATIENCE: break
    return best, bv, bt

E_prov = np.ascontiguousarray(emb[:, :128])   # embeddings fournis
E_all = emb                                    # fournis + BERT/CLIP (PCA)

variants = [('A_base',      E_prov, True),
            ('B_bert_clip', E_all,  True),
            ('C_sans_id',   E_prov, False)]

res, vals, tests = {}, [], []
for name, E, use_id in variants:
    b, v, t = run(name, E, use_id)
    res[name] = b; vals.append(v); tests.append(t)
    np.save(f'{OUT}/{name}_test.npy', t); np.save(f'{OUT}/{name}_valid.npy', v)
    print(f'==> {name}: best valid AUC {b:.5f}\n')

ens_v = np.mean(vals, axis=0)
ens_auc = roc_auc_score(va['y'].numpy(), ens_v)
print('\n===== RÉSUMÉ =====')
for k, v in res.items(): print(f'{k:12s} {v:.5f}')
print(f'{"ENSEMBLE":12s} {ens_auc:.5f}')

best_name = max(res, key=res.get)
if ens_auc >= res[best_name]:
    final, label = np.mean(tests, axis=0), 'ENSEMBLE'
else:
    final, label = tests[list(res).index(best_name)], best_name

sub = pd.DataFrame({'ID': te['ID'], 'Task1&2': final})
assert len(sub) == len(te['tgt']) and sub['ID'].is_unique
assert np.isfinite(sub['Task1&2']).all() and sub['Task1&2'].between(0, 1).all()
sub.to_csv(OUT + '/predictioin.csv', index=False)
with zipfile.ZipFile(OUT + '/prediction.zip', 'w', compression=zipfile.ZIP_DEFLATED) as z:
    z.write(OUT + '/predictioin.csv', arcname='predictioin.csv')
print(f'\nZip créé avec : {label} -> {OUT}/prediction.zip')

import numpy as np, pandas as pd, pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

cols = ['user_id', 'item_id', 'timestamp', 'label', 'likes_level', 'views_level']
trd = pq.read_table(D + 'train.parquet', columns=cols).to_pandas()
vad = pq.read_table(D + 'valid.parquet', columns=cols).to_pandas()
ted = pq.read_table(D + 'test_unlabeled.parquet',
                    columns=[c for c in cols if c != 'label']).to_pandas()

print('--- Dates (min -> max) ---')
for n, d in [('train', trd), ('valid', vad), ('test', ted)]:
    print(n, pd.to_datetime(d.timestamp.min(), unit='ms'), '->', pd.to_datetime(d.timestamp.max(), unit='ms'))

print('\n--- Recouvrement avec le train ---')
for n, d in [('valid', vad), ('test', ted)]:
    print(n, '| users vus dans train: %.3f | items vus dans train: %.3f' %
          (d.user_id.isin(trd.user_id).mean(), d.item_id.isin(trd.item_id).mean()))

prior = trd.label.mean()
print('\nTaux de clic moyen (train): %.4f' % prior)

def te_auc(key, k=20):
    g = trd.groupby(key).label.agg(['sum', 'count'])
    enc = (g['sum'] + prior * k) / (g['count'] + k)
    s = vad[key].map(enc).fillna(prior)
    return roc_auc_score(vad.label, s)

print('\n--- AUC sur valid avec UNE seule information ---')
print('taux de clic par vidéo (item_id) : %.4f' % te_auc('item_id'))
print('taux de clic par utilisateur     : %.4f' % te_auc('user_id'))
print('likes_level seul                 : %.4f' % roc_auc_score(vad.label, vad.likes_level))
print('views_level seul                 : %.4f' % roc_auc_score(vad.label, vad.views_level))

import os, glob, zipfile, gc
import numpy as np, pandas as pd, torch
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

OUT = '/kaggle/working/exp8'
os.makedirs(OUT, exist_ok=True)

ytr = tr['y'].numpy().astype(np.float32)
yva = va['y'].numpy()
itr = tr['tgt'].numpy().astype(np.int64)

# ---------- stats vidéo (sans fuite pour le train : 5 folds) ----------
cnt = np.bincount(itr, minlength=n_items).astype(np.float32)
pos = np.bincount(itr, weights=ytr, minlength=n_items).astype(np.float32)
prior, K = float(ytr.mean()), 20
te_full = (pos + prior * K) / (cnt + K)

rng = np.random.RandomState(0)
fold = rng.randint(0, 5, len(itr))
te_tr = np.zeros(len(itr), np.float32)
for f in range(5):
    m = fold == f
    c = np.bincount(itr[~m], minlength=n_items)
    p = np.bincount(itr[~m], weights=ytr[~m], minlength=n_items)
    te_tr[m] = ((p + prior * K) / (c + K))[itr[m]]

# ---------- features (calculées sur GPU) ----------
Ep = torch.tensor(E_prov, device=dev)
Ep = Ep / (Ep.norm(dim=1, keepdim=True) + 1e-6)
logcnt = torch.tensor(np.log1p(cnt), device=dev)

def feats(d):
    n = len(d['tgt']); cols = []
    for i in range(0, n, 8192):
        s = slice(i, min(i + 8192, n))
        seq = d['seq'][s].to(dev).long(); tg = d['tgt'][s].to(dev).long()
        lk = d['lk'][s].to(dev).float(); vw = d['vw'][s].to(dev).float()
        m = seq > 0
        Ln = m.sum(1).float()
        sim = (Ep[seq] * Ep[tg].unsqueeze(1)).sum(-1)
        simz = sim.masked_fill(~m, 0)
        mean_sim = simz.sum(1) / (Ln + 1e-6)
        max_sim = sim.masked_fill(~m, -1).max(1).values
        last_sim = sim[:, -1] * m[:, -1]
        last5 = simz[:, -5:].sum(1) / (m[:, -5:].sum(1).float() + 1e-6)
        in_hist = (seq == tg.unsqueeze(1)).any(1).float()
        hp = (logcnt[seq] * m).sum(1) / (Ln + 1e-6)
        lt = logcnt[tg]
        cols.append(torch.stack([Ln, mean_sim, max_sim, last_sim, last5,
                                 in_hist, hp, lt, hp - lt, lk, vw], 1).cpu().numpy())
    return np.concatenate(cols).astype(np.float32)

names = ['hist_len', 'mean_sim', 'max_sim', 'last_sim', 'last5_sim', 'in_hist',
         'hist_pop', 'tgt_pop', 'pop_diff', 'likes', 'views', 'item_te']
Xtr = np.column_stack([feats(tr), te_tr])
Xva = np.column_stack([feats(va), te_full[va['tgt'].numpy()]])
Xte = np.column_stack([feats(te), te_full[te['tgt'].numpy()]])
print('Features:', Xtr.shape, Xva.shape, Xte.shape)

# ---------- LightGBM ----------
params = dict(objective='binary', metric='auc', learning_rate=0.05, num_leaves=127,
              min_data_in_leaf=200, feature_fraction=0.85, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=42)
dtr = lgb.Dataset(Xtr, ytr, feature_name=names)
dva = lgb.Dataset(Xva, yva, reference=dtr)
gbm = lgb.train(params, dtr, num_boost_round=1500, valid_sets=[dva],
                callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])
pv = gbm.predict(Xva, num_iteration=gbm.best_iteration)
pt = gbm.predict(Xte, num_iteration=gbm.best_iteration)
auc_g = roc_auc_score(yva, pv)
print(f'\nLightGBM valid AUC: {auc_g:.5f}')
imp = sorted(zip(names, gbm.feature_importance('gain')), key=lambda x: -x[1])
for n_, g_ in imp: print(f'  {n_:10s} {g_:,.0f}')
np.save(OUT + '/lgb_valid.npy', pv); np.save(OUT + '/lgb_test.npy', pt)

# ---------- mélange avec les DIN sauvegardés ----------
rk = lambda x: rankdata(x) / len(x)
files = sorted(glob.glob('/kaggle/working/exp6/A_*_valid.npy')) or \
        sorted(glob.glob('/kaggle/working/exp5/A_base_valid.npy'))
files += sorted(glob.glob('/kaggle/working/exp7/bst_valid.npy'))
best, final, label = auc_g, pt, 'LIGHTGBM'
if files:
    print('\nModèles mélangés :', [os.path.basename(f) for f in files])
    dv = np.mean([rk(np.load(f)) for f in files], axis=0)
    dt = np.mean([rk(np.load(f.replace('_valid', '_test'))) for f in files], axis=0)
    print(f'DIN/Transformer moyenne seule : {roc_auc_score(yva, dv):.5f}')
    for w in np.arange(0.1, 1.0, 0.1):
        sc = roc_auc_score(yva, w * rk(pv) + (1 - w) * dv)
        print(f'  {int(w*100):3d}% LightGBM : {sc:.5f}')
        if sc > best:
            best, final, label = sc, w * rk(pt) + (1 - w) * dt, f'MELANGE_{int(w*100)}%_LGB'

sub = pd.DataFrame({'ID': te['ID'], 'Task1&2': final})
assert len(sub) == len(te['tgt']) and sub['ID'].is_unique
assert np.isfinite(sub['Task1&2']).all() and sub['Task1&2'].between(0, 1).all()
sub.to_csv(OUT + '/predictioin.csv', index=False)
with zipfile.ZipFile(OUT + '/prediction.zip', 'w', compression=zipfile.ZIP_DEFLATED) as z:
    z.write(OUT + '/predictioin.csv', arcname='predictioin.csv')
print(f'\nZip créé avec : {label} (valid AUC {best:.5f}) -> {OUT}/prediction.zip')

import os, gc, glob, time, zipfile, random
import numpy as np, pandas as pd, pyarrow.parquet as pq
import torch, torch.nn as nn
from sklearn.metrics import roc_auc_score

for v in ['tr', 'va', 'te', 'model', 'opt', 'emb']:
    globals().pop(v, None)
gc.collect()
if torch.cuda.is_available(): torch.cuda.empty_cache()

L, BS, LR, WD = 64, 4096, 1e-3, 1e-5
EPOCHS, PATIENCE = 16, 3
SEEDS = [42, 43, 44]
OUT = '/kaggle/working/exp9'
os.makedirs(OUT, exist_ok=True)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', dev)

D = os.path.dirname(glob.glob('/kaggle/input/**/train.parquet', recursive=True)[0]) + '/'

def pad_seq(col, L=L):
    arr = col.combine_chunks()
    off = arr.offsets.to_numpy().astype(np.int64)
    val = arr.values.to_numpy().astype(np.int64)
    start, end = off[:-1], off[1:]
    mat = np.zeros((len(start), L), dtype=np.int64)
    for j in range(L):
        idx = end - 1 - j
        ok = idx >= start
        mat[:, L - 1 - j] = np.where(ok, val[np.clip(idx, 0, len(val) - 1)], 0)
    return mat

def load(name, has_label=True):
    t = pq.read_table(D + name + '.parquet')
    out = dict(seq=torch.tensor(pad_seq(t['hist_seq'])),
               tgt=torch.tensor(t['item_id'].to_numpy()),
               lk=torch.tensor(t['likes_level'].to_numpy()),
               vw=torch.tensor(t['views_level'].to_numpy()))
    if has_label:
        out['y'] = torch.tensor(t['label'].to_numpy()).float()
    else:
        out['ID'] = t['ID'].to_numpy() if 'ID' in t.column_names else np.arange(t.num_rows)
    return out

print('Loading data...')
tr, va, te = load('train'), load('valid'), load('test_unlabeled', False)
print('Train', len(tr['tgt']), '| Valid', len(va['tgt']), '| Test', len(te['tgt']))

info = pd.read_parquet(D + 'item_info.parquet').sort_values('item_id')
emb = np.stack(info['item_emb_d128'].values).astype(np.float32)
n_items = len(info)
assert max(int(d[k].max()) for d in (tr, va, te) for k in ('seq', 'tgt')) < n_items

class Net(nn.Module):
    def __init__(s, emb, n_items, d=64):
        super().__init__()
        s.mm = nn.Embedding.from_pretrained(torch.tensor(emb), freeze=True)
        s.proj = nn.Linear(emb.shape[1], d)
        s.id = nn.Embedding(n_items, d, padding_idx=0)
        s.lk = nn.Embedding(16, 16)
        s.vw = nn.Embedding(16, 16)
        s.att = nn.Sequential(nn.Linear(4 * d, 64), nn.ReLU(), nn.Linear(64, 1))
        s.mlp = nn.Sequential(nn.Linear(2 * d + 32, 256), nn.ReLU(), nn.Dropout(0.2),
                              nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1))
    def item(s, x): return s.id(x) + s.proj(s.mm(x))
    def forward(s, seq, tgt, lk, vw):
        h, t = s.item(seq), s.item(tgt)
        te_ = t.unsqueeze(1).expand_as(h)
        a = s.att(torch.cat([h, te_, h - te_, h * te_], -1)).squeeze(-1)
        a = a.masked_fill(seq == 0, -1e9)
        u = (torch.softmax(a, 1).unsqueeze(-1) * h).sum(1)
        return s.mlp(torch.cat([u, t, s.lk(lk), s.vw(vw)], -1)).squeeze(-1)

def batch(d, idx):
    return [d[k][idx].to(dev) for k in ('seq', 'tgt', 'lk', 'vw')]

@torch.no_grad()
def predict(model, d, bs=8192):
    model.eval(); out = []
    for i in range(0, len(d['tgt']), bs):
        idx = torch.arange(i, min(i + bs, len(d['tgt'])))
        out.append(torch.sigmoid(model(*batch(d, idx))).cpu())
    return torch.cat(out).numpy()

N = len(tr['tgt'])
yv = va['y'].numpy()

