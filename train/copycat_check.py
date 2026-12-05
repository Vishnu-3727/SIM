"""Copycat check: held-out step-0 error per action group, normal vs with arm-joint state / images shuffled across frames.
A model that aims from vision keeps rarm roughly flat under 'arm shuffled'. Usage: python copycat_check.py ckpt [ckpt ...]"""
import sys, torch, compare_ckpts as C
ARM = [50, 51] + list(range(53, 65))
torch.manual_seed(0)
fp, lh, rh, st, acts, idxs, ep_start, stride = C.load_data(C.select_episodes('~/ecm_data/cache_all24', None, [], 0.1))
perm = torch.randperm(len(st))
st_arm = st.clone(); st_arm[:, ARM] = st[perm][:, ARM]
for path in sys.argv[1:]:
    ck = torch.load(path, map_location='cpu', weights_only=False)
    tg = C.make_targets(acts, idxs, int(ck["horizon"]))
    for name, args in (("normal", (fp, lh, rh, st)), ("arm shuffled", (fp, lh, rh, st_arm)), ("images shuffled", (fp[perm], lh[perm], rh[perm], st))):
        r = C.eval_ckpt(ck, *args, ep_start, stride, tg, 256, torch.device('cpu'))
        print(f"{path.split('/')[-1]:12s} {name:16s} step0 {r[0]:.4f} larm {r[2]:.4f} rarm {r[3]:.4f} grip {r[4]:.4f} base {r[5]:.4f}", flush=True)
