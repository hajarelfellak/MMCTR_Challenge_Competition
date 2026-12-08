def train_one(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = Net(emb, n_items).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.88)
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
        sched.step()
        vp = predict(model, va)
        auc = roc_auc_score(yv, vp)
        print(f'seed {seed} | epoch {ep+1}/{EPOCHS} | valid AUC {auc:.5f} | {time.time()-t0:.0f}s')
        if auc > best:
            best, wait, bv, bt = auc, 0, vp, predict(model, te)
        else:
            wait += 1
            if wait >= PATIENCE:
                print('Early stopping'); break
    return best, bv, bt

vals, tests, bests = [], [], []
for s in SEEDS:
    b, v, t = train_one(s)
    bests.append(b); vals.append(v); tests.append(t)
    np.save(f'{OUT}/seed{s}_valid.npy', v); np.save(f'{OUT}/seed{s}_test.npy', t)
    print(f'==> seed {s}: best valid AUC {b:.5f}\n')

ens = roc_auc_score(yv, np.mean(vals, axis=0))
print('===== RÉSUMÉ =====')
for s, b in zip(SEEDS, bests): print(f'seed {s}: {b:.5f}')
print(f'ENSEMBLE: {ens:.5f}')

final = np.mean(tests, axis=0)
sub = pd.DataFrame({'ID': te['ID'], 'Task1&2': final})
assert len(sub) == len(te['tgt']) and sub['ID'].is_unique
assert np.isfinite(sub['Task1&2']).all() and sub['Task1&2'].between(0, 1).all()
sub.to_csv(OUT + '/predictioin.csv', index=False)
with zipfile.ZipFile(OUT + '/prediction.zip', 'w', compression=zipfile.ZIP_DEFLATED) as z:
    z.write(OUT + '/predictioin.csv', arcname='predictioin.csv')
print('Zip créé ->', OUT + '/prediction.zip')