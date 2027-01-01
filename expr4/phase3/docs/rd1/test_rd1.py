"""End-to-end tests of rd1_extract.py, rd1_analyze.py and rd1_rules.py on synthetic data.  python test_rd1.py   (about a minute; no RD1 run is read)"""
import copy, csv, io, json, sys, tempfile, contextlib, hashlib
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
import rd1_rules as Q, rd1_analyze as Z, rd1_power as W, band_reward as B, rd1_make_constants as M, rd1_extract as X
from eq1_extract import LEV
K = Q.K; P, ORDER, LP, MP, REAL, _ = M.load(); BASE = REAL["base"]; N = 0


def ok(x, what):
    global N; N += 1
    if not x: raise SystemExit(f"FAIL: {what}")


def refuses(f, word):
    try: f()
    except SystemExit as e: return word in str(e)
    return False


STD = {"formula": "std_plus_epsilon", "ddof": 0, "epsilon": 1e-4}


def tables(pic, ratio=2.4, gain=None, gains={}):
    """clips: the finished Base table + the mean drift of a picture + half of the prompt residuals of a finished run; training log: pool clips.
    Arms B and C raise their own reward by (own gain of arm A in pool sd) / ratio"""
    row = lambda a, s, n, p, L, m: dict(arm=a, seed=s, update=n, prompt_id=p, m3=m, clap=.3, centroid_hz=2000, rolloff85_hz=4000, bw30_hz=9000, peak=.89, rms=.1, silent="False", end=".") | dict(zip(LEV, L))
    C = [row("base", 0, 0, p, BASE[i, :16], BASE[i, 16]) for i, p in enumerate(ORDER)]; T, meta = [], {"skipped": [], "notes": [], "renamed": {}, "config": {}, "run": {}, "fad": {}, "m3_round1_finished_run": {}}
    gA = pic["A"] @ np.array(K["arms"]["A"]["w"]) / K["pool"]["A"]["sigma"]
    for a in "ABCW":
        gain_ = gA / ratio * K["pool"][a]["sigma"] if gain is None else gain; gain_ = gains.get(a, gain_); al, w = K["arms"][a]["alpha"], np.array(K["arms"][a]["w"])
        for j, s in enumerate((42, 43, 44)):
            x = REAL[f"shuf_s{s}"][:, :16] - BASE[:, :16]; D = pic[a] * (1 + .05 * (j - 1)) + .5 * (x - x.mean(0))
            for n in (125, 50):
                d = D * (1 if n == 125 else .5); m = BASE[:, 16] + (gain_ * (1 if n == 125 else .5) - d @ w if al else 0)
                C += [row(a, s, n, p, BASE[i, :16] + d[i], m[i]) for i, p in enumerate(ORDER)]
            it = f"RD_{a}_s{s}"; meta["config"][it] = {"seed": s, "band_reward": {"alpha": al, "w": w.tolist()}}; meta["run"][it] = {"standardisation": dict(STD), "continued_from": []}; g = np.random.default_rng(s)
            for r in range(1, 126):
                p = g.integers(50); k = g.choice(32, 4, replace=False); rew = al * MP[p, k] + LP[p, k] @ w; x32 = np.float32(rew); adv = np.clip((x32 - x32.mean()) / (x32.std() + np.float32(1e-4)), -5, 5)      # the trainer: single precision
                T += [dict(item=it, round=r, prompt_id=P[p], clip=c, peak=B.PEAK, m3=MP[p, k[c]], reward_used=rew[c], advantage=adv[c], end=".") | dict(zip(LEV, LP[p, k[c]])) for c in range(4)]
                if r == 1: meta["m3_round1_finished_run"][str(s)] = MP[p, k].tolist()
    return C, meta, T


def save(t, C, meta, T):
    t.mkdir(); (t / "META.json").write_text(json.dumps(meta))
    for n, R in (("CLIPS.csv", C), ("TRAIN.csv", T)):
        with open(t / n, "w", newline="") as f: w = csv.DictWriter(f, list(R[0])); w.writeheader(); w.writerows(R)


sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
H = {k: hashlib.sha256(k.encode()).hexdigest() for k in ("A50", "A125", "B50", "M50", "M125")}


def quiet(f, *a):
    with contextlib.redirect_stdout(io.StringIO()) as o: y = f(*a)
    return y, o.getvalue()


def configs(s, arm="A"):
    """(new, finished) in the three shapes of the finished runs: top-level seed 42 everywhere; seed 42 has no train.ext.seed and changed = ['rounds']"""
    old = {"experiment": "expr4", "sample_rate": 48000, "seed": 42, "train": {"rounds": 125, "checkpoint_rounds": [0, 50, 100, 125], "advantage": {"clip": 5., "eps": 1e-4}, "max_grad_norm": 1., "optimizer": {"name": "adamw", "weight_decay": .01}, "methods": {"diffusion_nft": {"arm": "A3", "learning_rate": 1e-4}},
           "lora": {"alpha": 8, "dropout": 0., "init_seed": s, "r": 8, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}, "ext": {"changed": ["rounds"]} | ({} if s == 42 else {"seed": s, "changed": ["rounds", "seed"]})}}
    new = copy.deepcopy(old); new["train"]["ext"]["band_reward"] = {"alpha": K["arms"][arm]["alpha"], "w": list(K["arms"][arm]["w"])}; new["train"]["ext"]["changed"] = sorted([*old["train"]["ext"]["changed"], "band_reward"]); return new, old


CHANGES = ((lambda c: c["train"]["methods"]["diffusion_nft"].update(learning_rate=2e-4), "train.methods.diffusion_nft.learning_rate"), (lambda c: c["train"].update(max_grad_norm=3.5), "train.max_grad_norm"), (lambda c: c["train"]["checkpoint_rounds"].append(150), "train.checkpoint_rounds"), (lambda c: c["train"]["optimizer"].update(weight_decay=.1), "train.optimizer.weight_decay"), (lambda c: c.update(base="other"), "base"), (lambda c: c.update(name="x"), "name"),
           (lambda c: c["train"].pop("rounds"), "train.rounds"), (lambda c: c["train"]["ext"].update(reward_sign="negate"), "train.ext.reward_sign"), (lambda c: c.update(seed=43), "seed"), (lambda c: c["train"]["ext"].update(changed=["rounds"]), "train.ext.changed"), (lambda c: c["train"]["ext"].update(changed=["band_reward", "lr", "rounds"]), "train.ext.changed"), (lambda c: c["train"]["ext"].pop("changed"), "train.ext.changed"))


def config_tests(r):
    """the config rule, the mode --config with its exit codes, and the stamps"""
    import shutil, yaml
    r.mkdir(); a, b = r / "new.yaml", r / "old.yaml"
    def code(new, old, *it): a.write_text(yaml.safe_dump(new)); b.write_text(yaml.safe_dump(old)); return quiet(X.check, "--config", str(a), str(b), *it)
    for s in (42, 43, 44):
        new, old = configs(s); ok(X.config_differences(new, old) == [] and X.real_seed(new) == s and code(new, old)[0] == code(new, old, f"RD_A_s{s}")[0] == 0, f"the config shape of seed {s}: accepted"); ok(code(new, old, "RD_A_s43" if s != 43 else "RD_A_s44")[0] == 1, "the config of another seed"); ok(code(new, old, f"RD_B_s{s}")[0] == 1, "the weights of another arm")
        for f, key in CHANGES:
            n = copy.deepcopy(new); f(n); ok(key in X.config_differences(n, old) and len(X.config_differences(n, old)) == 1 and code(n, old)[0] == 1, f"seed {s}, config differs in {key}: named, exit code 1")
    new, old = configs(43)
    for f, word in ((lambda e: e["band_reward"]["w"].__setitem__(4, .1), "has not the alpha"), (lambda e: e["band_reward"].update(alpha=1.), "has not the alpha"), (lambda e: e.pop("band_reward"), "is missing"), (lambda e: e["band_reward"].update(w=["a"] * 16), "has not the alpha"), (lambda e: e["band_reward"].update(extra=1), "other keys")):
        n = copy.deepcopy(new); f(n["train"]["ext"]); y = code(n, old); ok(y[0] == 1 and word in y[1], f"--config: {word}")
    n, o = copy.deepcopy(new), copy.deepcopy(old); n["train"]["lora"]["init_seed"] = o["train"]["lora"]["init_seed"] = 42; ok(code(n, o)[0] == 1, "init_seed is not the seed")
    import subprocess
    go = lambda *v: subprocess.run([sys.executable, "-B", str(X.HERE / "rd1_extract.py"), *v], capture_output=True, text=True, cwd=r).returncode
    code(new, old); ok(go("--config", str(a), str(b), "RD_A_s43") == 0, "exit code 0 from the command line"); new["train"]["rounds"] = 1; code(new, old); ok(go("--config", str(a), str(b), "RD_A_s43") == 1 and go("--other", "x") != 0, "exit code 1 from the command line")
    k = r / "pack"; k.mkdir(); names = [x.split(None, 1)[1] for x in (X.HERE / "SHA256SUMS").read_text().splitlines()]
    for x in (*names, "SHA256SUMS"): shutil.copy(X.HERE / x, k / x)
    ok(X.stamped(k) == sha(X.HERE / "SHA256SUMS"), "the stamps of the package hold"); t = (k / "rd1_constants.json").read_text(); i = t.index('"ratio_limit"'); (k / "rd1_constants.json").write_text(t[:i] + t[i:].replace("1.8", "1.9", 1), newline="\n")
    ok(t != (k / "rd1_constants.json").read_text() and refuses(lambda: X.stamped(k), "rd1_constants.json"), "an edited rule is refused and the file is named"); q = k / "SHA256SUMS"; q.write_text("".join(x + "\n" for x in q.read_text().splitlines() if "constants.json" not in x)); ok(refuses(lambda: X.stamped(k), "rd1_constants.json"), "a stamp list without the constants"); q.unlink(); ok(refuses(lambda: X.stamped(k), "missing"), "no stamp list")
    h = X.HERE
    try:
        shutil.copy(h / "SHA256SUMS", q); X.stamped.__defaults__ = (k,); ok(refuses(lambda: Z.main(str(r), str(r / "o.json")), "rd1_constants.json") and refuses(lambda: X.main(str(r), str(r / "o")), "rd1_constants.json") and refuses(lambda: X.check("--config", str(a), str(b)), "rd1_constants.json"), "all three programs check the stamps first")
    finally: X.stamped.__defaults__ = (h,)
    for text, want in (("RD_A_s42 = RD_A_s42_r2\nRD50_A = RD50_A_r13\n\n", {"RD_A_s42": "RD_A_s42_r2", "RD50_A": "RD50_A_r13"}), *((x, None) for x in ("RD_A_s42 = RD_A_s42_r1", "RD_A_s42 = RD_A_s42", "RD_A_s42 = RD_A_s43_r2", "RD_A_s42 = RD_A_s42_r02", "RD_A_s42 = RD_A_s42_r2x", "RD_A_s42=RD_A_s42_r2", "P2_RSF_base_s42 = P2_RSF_base_s42_r2", "RD_A_s42", "RD_A_s42 = RD_A_s42_r2\nRD_A_s42 = RD_A_s42_r3"))):
        (r / "map.txt").write_text(text); ok(X.renamed(r / "map.txt") == want if want else refuses(lambda: X.renamed(r / "map.txt"), "renamed items"), f"mapping {text!r}")
    ok(X.renamed("") == {}, "no mapping file")


# the columns of the real tables, in their order
MANIFEST = "model,prompt_id,k,seed,cfg_scale,steps,path,sha256,gen_seconds,peak,gpu,block,checkpoint,checkpoint_sha256,caption_sha256,rms,silent,retries,dit_calls,dit_rows,uncond_null,notes"
PER_CLIP = "prompt_id,k,model,cfg_scale,steps,m3,clap,kl_passt,centroid_hz,rolloff85_hz,hf_ratio,bw30_hz,peak,rms,silent,gen_seconds,block,path,sha256"
TRAINING = "round,prompt_sample_id,seeds,raw_rewards,raw_reward_0,raw_reward_1,raw_reward_2,raw_reward_3,reward_mean,reward_std,loss_input_values,loss_input_0,loss_input_1,loss_input_2,loss_input_3,loss,grad_norm,lr,optimizer_steps,backward_calls,skipped,logprob_check_max,seconds,peak_vram_gb,rss_gb,method,loss_input_kind,zero_variance,advantage_0,advantage_1,advantage_2,advantage_3,optimizer_steps_cum,backward_calls_cum,skipped_cum,generated_samples,gen_retries,reference_deviation,ddpo_kl,ddpo_clip_fraction,ddpo_ratio_outside_fraction,ddpo_parity_events,ddpo_first_pass_max,ddpo_mean_gap_max,nft_policy_loss,nft_old_deviation,nft_old_decay,silent_clips,audio_peak_max,seconds_rollout,seconds_reward,seconds_update,peak_vram_reserved_gb,rss_tree_gb,gpu_used_gb,group_size,seed_salt,timesteps,advantage_kind,advantage_values,sigma_pool2,loss_scale,iw_raw,kl_beta_used,reference_coefficient_used,dual_D,dual_next,two_stage_gap,two_stage_threshold,two_stage_expanded,two_stage_budget_blocked,prompt_index,prompt_p,sampling_entropy,sampling_kl_uniform"


def yaml_text(c, fingerprint):
    """a resolved config as the trainer writes it: the first line has the sha256 of the content and the fingerprint of run/STATUS.json"""
    import yaml
    h = hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":")).encode()).hexdigest(); return f"# resolved Expr4 config; sha256(full) = {h}; train fingerprint = {fingerprint}\n" + yaml.safe_dump(c)


class Tree:
    """a small result tree with the key names, columns and file places of the real one: Base, the finished M3 run and arm A of one seed, the items RD50_A (two models in one table) and RD50_M3,
    with real audio.  As in the real records, `outputs` of a training run has neither run/evd/manifest.csv nor run/resolved_config.yaml; the three rd1_ files are registered.
    name: the folder of RD_A_s42.  For edit: t tables, j and y files, res `result`, gpu, state, reg {item: {file: sha256 or None}} changes of `outputs`, head {config: first line}"""
    def __init__(self, r, name="RD_A_s42", fifty="RD50_A", edit=None):
        import shutil, soundfile
        shutil.rmtree(r, ignore_errors=True); self.r, self.name = r, name; self.t = t = {}; new, old = configs(42); m3 = "P2_RSF_base_s42"; g = np.random.default_rng(0); self.gpu, self.state, self.reg, self.head, self.res = {}, {}, {}, {}, {}
        (r / "ext/audio").mkdir(parents=True); soundfile.write(r / "ext/audio/x.wav", .1 * g.standard_normal((48000, 2)), 48000, subtype="PCM_24"); self.wav = (r / "ext/audio/x.wav").read_bytes(); h = hashlib.sha256(self.wav).hexdigest()
        def item(folder, sub, sets):
            f = f"ext/{folder}/{sub}"; A, B_ = [], []
            for spec, c in sets:
                w = spec.replace(":", "_"); state = "ext/{}/run/checkpoints/round_{}/state.pt".format(spec.split(":")[1], spec[-3:]) if ":" in spec else ""
                for i, p in enumerate(ORDER):
                    x = dict(model=spec, prompt_id=p, k=0, seed=1000 + i, cfg_scale=1, steps=50, path=f"{f}audio/{w}/cfg1_s50/{p}_k0.wav", sha256=h, gen_seconds=1.5, peak=.1, gpu="card 1", block="evd" if sub else "w29", checkpoint=state, checkpoint_sha256=c, caption_sha256="0" * 64, rms=.1, silent=0, retries=0, dit_calls=50, dit_rows=1, uncond_null="", notes="")
                    A.append({k: x[k] for k in MANIFEST.split(",")}); B_.append({k: x.get(k, .1) for k in PER_CLIP.split(",")})
            t[f + "manifest.csv"], t[f + "per_clip.csv"] = A, B_
        item(X.BASE, "", [("base", "")]); item(m3, "run/evd/", [(f"ext:{m3}:r125", H["M125"])]); item(name, "run/evd/", [(f"ext:{name}:r125", H["A125"])]); item(fifty, "", [(f"ext:{name}:r050", H["A50"]), ("ext:RD_A_s43:r050", H["B50"])]); item("RD50_M3", "", [(f"ext:{m3}:r050", H["M50"])])
        t[f"ext/{name}/run/rd1_training_clips.csv"] = [{c: 1 for c in X.LOG}]; self.j, self.y = {}, {}
        for n, c, a, b in ((name, new, "A50", "A125"), (m3, old, "M50", "M125")):
            f = f"ext/{n}/run/"; t[f + "training_log.csv"] = [dict.fromkeys(TRAINING.split(","), "") | {"round": i, "raw_rewards": "1.0;2.0;3.0;4.0"} for i in (1, 2)]; self.y[f + "resolved_config.yaml"] = c; self.res[n] = {"run_dir": f[:-1], "evd_dir": f + "evd", "evd": {"spec": f"ext:{n}:r125", "round": 125, "checkpoint_sha256": H[b], "n_clips": 100, "per_clip_path": "run/evd/per_clip.csv", "mock_rm": False}}
            self.j[f + "STATUS.json"] = {"state": "PASS", "stage": "train", "checkpoints": {"latest": H["B50"], "round_050": H[a], "round_125": H[b]}, "fingerprint": H[a]}; self.j[f + "evd/set_metrics.json"] = {f"D100|ext:{n}:r125|cfg1|s50": {"fad": 2.5}}
            for k, v in ((50, H[a]), (125, H[b])): self.j[f"{f}checkpoints/round_{k:03d}/META.json"] = {"round": k, "state_sha256": v, "lora_sha256": "0" * 64, "fingerprint": H[a]}
        self.j[f"ext/{name}/run/rd1_run.json"] = {"standardisation": STD, "checkpoints": {"50": H["A50"], "125": H["A125"]}, "continued_from": []}
        if edit: edit(self)
        for p, R in t.items():
            (r / p).parent.mkdir(parents=True, exist_ok=True)
            if isinstance(R, str): (r / p).write_text(R); continue
            with open(r / p, "w", newline="") as f: w = csv.DictWriter(f, list(R[0]), extrasaction="ignore"); w.writeheader(); w.writerows(R)
        for p, x in self.j.items(): (r / p).parent.mkdir(parents=True, exist_ok=True); (r / p).write_text(json.dumps(x))
        for p, c in self.y.items(): x = yaml_text(c, self.j.get(p.replace("resolved_config.yaml", "STATUS.json"), {}).get("fingerprint", "0" * 64)); (r / p).write_text(self.head[p] + x[x.index("\n"):] if p in self.head else x)
        for it in {p.split("/")[1] for p in t}:
            f = f"ext/{it}/"; train = it in (name, m3); listed = [f + "run/" + x for x in ("training_log.csv", "checkpoints/round_125/META.json", "evd/per_clip.csv", "evd/set_metrics.json", "rd1_training_clips.csv", "rd1_run.json")] if train else [f + "manifest.csv", f + "per_clip.csv"]
            o = {p: sha(r / p) for p in listed if (r / p).is_file()} | ({f + "run/checkpoints/round_125/state.pt": H["A125" if it == name else "M125"]} if train else {}); o = {k: v for k, v in (o | self.reg.get(it, {})).items() if v}; res = self.res.get(it, {"checks": {"gpu": "card 1"}, "design_clips": 100})
            if train and "evd" in res: res["evd"].setdefault("per_clip_sha256", sha(r / f / "run/evd/per_clip.csv"))
            (r / "ext" / it / "STATUS.json").write_text(json.dumps({"state": self.state.get(it, "PASS"), "stage": f"ext:{it}", "host_gpu": self.gpu.get(it, "card 1"), "experiment": it, "type": "train_variant" if train else "gen_eval", "mock_rm": False, "limited": False, "failed": [], "gpu": self.gpu.get(it, "card 1"), "outputs": o, "result": res}))

    def write_audio(self):
        for p, R in self.t.items():
            if p.endswith("per_clip.csv"):
                for x in R: (self.r / x["path"]).parent.mkdir(parents=True, exist_ok=True); (self.r / x["path"]).write_bytes(self.wav)


@contextlib.contextmanager
def one_arm(runs=("RD_A_s42",), early=("RD50_A", "RD50_M3")):
    k = (X.RUNS, X.EARLY, X.SEEDS); X.RUNS, X.EARLY, X.SEEDS = list(runs), list(early), (42,)
    try: yield
    finally: X.RUNS, X.EARLY, X.SEEDS = k


def tree_tests(r):
    """one arm and one seed: configs, records, checkpoints, tables, names"""
    it, run, fin = "RD_A_s42", "ext/RD_A_s42/run/", "ext/P2_RSF_base_s42/run/"; e125, e50 = run + "evd/", "ext/RD50_A/"
    def go(edit=None, names=None, **k):
        t = Tree(r, edit=edit, **k); notes = []; rec = X.run_record(r, it, (names or {}).get(it)); return [x[:3] for x in X.sources(r, [], {it: rec[1]}, names, notes)], rec[0]["notes"] + notes, rec, t
    with one_arm():
        y = go(); ok(y[0] == [("base", 0, 0), ("A", 42, 125), ("A", 42, 50), ("M3", 42, 50)] and y[1] == [], f"a clean tree: {y[:2]}"); c, q = y[2]; ok(c["seed"] == 42 and c["band_reward"]["alpha"] == 0 and c["sha256"]["this run"] != c["sha256"]["finished M3 run"] and q["standardisation"] == STD, "only the reward differs: accepted")
        stop = lambda edit, word, what, **k: ok(refuses(lambda: go(edit, **k), word), what); cfg = lambda f: lambda t: f(t.y[run + "resolved_config.yaml"]); rec = lambda **k: lambda t: t.j[run + "rd1_run.json"].update(k)
        for f, key in CHANGES: stop(cfg(f), "finished M3 run in " + key, f"config differs in {key}: refused")
        stop(cfg(lambda c: c["train"]["ext"]["band_reward"].update(w=list(K["arms"]["W"]["w"]))), "those of RD_W", "the weights of another arm")
        stop(lambda t: t.y.pop(fin + "resolved_config.yaml"), "is missing", "finished config absent: refused"); stop(rec(checkpoints={"50": H["A50"], "125": H["A50"]}), "two different", "one checkpoint recorded twice"); stop(rec(checkpoints={"125": H["A125"]}), "two different", "no record at 50")
        stop(rec(checkpoints={"50": H["B50"], "125": H["A125"]}), "run/STATUS.json", "rd1_run.json against the trainer's own record")
        # the real layout: what the trainer registers and what it does not
        man = lambda f, **k: lambda t: [x.update(k) for x in t.t[f + "manifest.csv"]]; per = lambda f, **k: lambda t: [x.update(k) for x in t.t[f + "per_clip.csv"]]
        meta = lambda f, n: f"{f}checkpoints/round_{n}/META.json"; gone = lambda *p: lambda t: [(t.t if x in t.t else t.j).pop(x) for x in p]; reg = lambda k, p, v: lambda t: t.reg.update({k: {p: v}}); fo = "P2_RSF_base_s42"
        for k in (it, fo): o = json.loads((r / "ext" / k / "STATUS.json").read_text())["outputs"]; ok(f"ext/{k}/run/evd/manifest.csv" not in o and f"ext/{k}/run/resolved_config.yaml" not in o and (r / f"ext/{k}/run/evd/manifest.csv").is_file(), "the manifest inside a training run exists and is not registered")
        ok(go()[1] == [], "regression: so does the extraction")
        y = go(gone(e125 + "manifest.csv")); ok(len(y[0]) == 4 and len(y[1]) == 1 and "seeds not recorded" in y[1][0], "no manifest inside the run: the other records decide, a note on the seeds")
        stop(lambda t: (gone(e125 + "manifest.csv")(t), t.res[it]["evd"].update(checkpoint_sha256=H["A50"])), "not the recorded one", "no manifest and another state")
        stop(reg("RD50_A", e50 + "manifest.csv", None), "has no key", "the manifest of an evaluation item must be registered"); stop(reg(it, run + "checkpoints/round_125/state.pt", H["A50"]), "not the recorded one", "outputs has another state at 125"); stop(reg(it, run + "checkpoints/round_125/state.pt", None), "not the recorded one", "outputs has no state at 125")
        stop(reg(it, e125 + "per_clip.csv", "0" * 64), "differs from", "another table than the registered one"); stop(lambda t: t.res[it]["evd"].update(per_clip_sha256="0" * 64), "per_clip_sha256", "result.evd names another table"); stop(lambda t: t.res[it]["evd"].update(spec=f"ext:{it}:r050"), "evd.spec", "result.evd names another update")
        stop(per(e125, model=f"ext:{it}:r050"), "another model than", "the table at 125 is of update 50"); stop(reg(it, run + "resolved_config.yaml", "0" * 64), "differs from", "a registered config must match"); stop(lambda t: t.y.pop(run + "resolved_config.yaml"), "resolved_config.yaml is missing", "no config")
        for x in ("rd1_run.json", "rd1_training_clips.csv"): ok(refuses(lambda: (Tree(r, edit=reg(it, run + x, None)), quiet(X.main, r, r.parent / f"reg_{x}")), f"has no key '{run}{x}'"), f"{x} is new and must be registered")
        for n in ("050", "125"): stop(lambda t: t.j[meta(run, n)].update(state_sha256=H["B50"]), "give different sha256", f"META.json and run/STATUS.json disagree at {n}")
        ok(go(gone(run + "STATUS.json"))[1] == [f"{it}: the fingerprint of run/resolved_config.yaml is not confirmed by run/STATUS.json"], "no run/STATUS.json: META.json alone, a note"); stop(lambda t: (gone(run + "STATUS.json")(t), rec(checkpoints={"50": H["B50"], "125": H["A125"]})(t)), "the one the trainer recorded", "META.json alone: compared")
        ok(go(gone(run + "STATUS.json", meta(run, "050"), meta(run, "125")))[1] == [f"{it}: the fingerprint of run/resolved_config.yaml is not confirmed by run/STATUS.json"], "no record by the trainer: rd1_run.json, result.evd and outputs")
        y = go(lambda t: t.head.update({run + "resolved_config.yaml": "# nothing"})); ok(y[1] == [f"{it}: run/resolved_config.yaml has no checksum line"], "config without its checksum: a note"); y = go(lambda t: t.head.update({run + "resolved_config.yaml": yaml_text({"a": 1}, H["A50"]).splitlines()[0]})); ok(len(y[1]) == 1 and "does not have the checksum" in y[1][0], "config with another checksum: a note")
        ok(X.trainer_hashes(r, it) == {"50": H["A50"], "125": H["A125"]}, "the trainer's records are read"); Tree(r)
        for v, fine in (([], 1), ([50], 1), ([0, 100], 1), ([125], 0), ("no", 0), (None, 0), ([True], 0)): ok(go(rec(continued_from=v))[2][1]["continued_from"] == v if fine else refuses(lambda: go(rec(continued_from=v)), "continued_from"), f"continued_from {v}")
        # update 50: the model string, the checkpoint, the table of update 125 in the place of that of update 50
        stop(per(e50, model=f"ext:{it}:r125"), "(0 clips", "the table of update 125 offered as that of update 50"); stop(per(e50, model="s42"), "(0 clips", "the old model name"); stop(per(e50, model="ext:RD_B_s42:r050"), "(0 clips", "another run")
        stop(man(e50, model=f"ext:{it}:r125"), "another checkpoint than", "manifest: update 125 at 50"); stop(man(e50, checkpoint_sha256=H["A125"]), "not the recorded one", "the state of 125 loaded as that of 50"); stop(man(e50, checkpoint_sha256=H["B50"]), "not the recorded one", "a state of another arm at 50"); stop(man(e50, checkpoint_sha256=""), "not the recorded one", "no checkpoint hash")
        stop(lambda t: t.t[e50 + "manifest.csv"][7].update(checkpoint_sha256=H["B50"]), "not the recorded one", "one clip from another state"); stop(lambda t: t.t[e50 + "manifest.csv"].pop(5), "is not in manifest.csv", "a clip without a manifest row"); stop(man("ext/RD50_M3/", checkpoint_sha256=H["A50"]), "not the recorded one", "finished M3 run at 50: another state")
        y = go(gone(fin + "STATUS.json", meta(fin, "050"))); ok(len(y[1]) == 1 and "is not compared" in y[1][0], "finished M3 run without a record: a note")
        stop(man(e125, checkpoint_sha256=H["A50"]), "not the recorded one", "the state of 50 evaluated at 125"); stop(man(e125, model=f"ext:{it}:r050"), "another checkpoint than", "manifest: update 50 at 125"); stop(lambda t: t.res[it]["evd"].update(checkpoint_sha256=H["A50"]), "not the recorded one", "STATUS.json: another state"); stop(lambda t: t.res[it]["evd"].pop("checkpoint_sha256"), "not the recorded one", "STATUS.json: no state"); stop(lambda t: t.res[it]["evd"].update(round=50), "not 125", "STATUS.json: another update")
        # tables
        for f in (e125, e50, f"ext/{X.BASE}/"):
            for c in X.ITEM_COLUMNS: stop(lambda t: [x.pop(c) for x in t.t[f + "per_clip.csv"]], f"no column {c}", f"{f}: column {c} absent")
        for c in ("path", "sha256", "model", "checkpoint_sha256"): stop(lambda t: [x.pop(c) for x in t.t[e50 + "manifest.csv"]], f"no column {c}", f"manifest: column {c} absent")
        for f in (e125, e50): stop(lambda t: t.t[f + "per_clip.csv"][3].update(prompt_id="zz_foreign"), "not those of Base (for example zz_foreign", "one foreign prompt"); stop(lambda t: t.t[f + "per_clip.csv"][3].update(prompt_id=ORDER[4]), "(100 clips, 99 prompts)", "100 rows with a repeated prompt"); stop(lambda t: t.t[f + "per_clip.csv"].pop(5), "(99 clips", "99 clips")
        for p in ("ext/RD_B_s42/run/evd/audio/0.wav", f"ext/{it}/../RD_B_s42/0.wav", "ext/RD_A_s42x/0.wav", "/ext/RD_A_s42/0.wav"): stop(lambda t: t.t[e125 + "per_clip.csv"][9].update(path=p), "not in the folder of this item", f"a clip at {p}")
        stop(lambda t: t.t.update({e50 + "per_clip.csv": [x | {"path": x["path"].replace("RD50_A", "RD50_M3")} for x in t.t[e50 + "per_clip.csv"]]}), "not in the folder of this item", "a table that points at the clips of another item")
        y = go(lambda t: [x.update(path=x["path"].replace(X.BASE, "older_item")) for f in ("per_clip.csv", "manifest.csv") for x in t.t[f"ext/{X.BASE}/{f}"]]); ok(len(y[0]) == 4 and y[1] == [], "reused Base clips may lie in an older item")
        y = go(lambda t: (t.gpu.update({"RD50_A": "card 2"}), t.t[e125 + "manifest.csv"][0].update(seed=5))); ok(len(y[1]) == 2 and "1 of 100 clips have another evaluation seed" in y[1][0] and "card type card 2, Base card 1" in y[1][1], f"seeds and card: notes {y[1]}"); y = go(lambda t: [x.pop("seed") for x in t.t[e50 + "manifest.csv"]]); ok(len(y[1]) == 1 and "not recorded" in y[1][0], "no seeds: a note")
        Tree(r); ok(refuses(lambda: list(X.sources(r, [it], {})), f"{it} is in the skip list, so RD50_A must be there too"), "the run is skipped, its item at 50 is not"); ok([x[:3] for x in X.sources(r, [it, "RD50_A"], {})] == [("base", 0, 0), ("M3", 42, 50)], "both skipped")
        # the finished items before the runs
        # in this tree the "finished table" has the levels of the test clip and M3 = .1
        REAL_ = {"base": np.array([[*X.X.levels(0. + __import__("soundfile").read(r / "ext/audio/x.wav")[0]), .1]] * 100)}; load_, lev_, mem = Z.load, X.X.levels, {}; Z.load = lambda: (None, None, None, None, REAL_)
        X.X.levels = lambda x: mem[k] if (k := x.tobytes()) in mem else mem.setdefault(k, lev_(x))      # the 100 clips are the same: compute once
        def fin_(edit=None, audio=True): t = Tree(r, edit=edit); [t.write_audio()] if audio else None; return quiet(X.finished, r)
        base = lambda f: lambda t: f(t.t[f"ext/{X.BASE}/per_clip.csv"]); one = lambda y, w, what: ok(len(y[0]) == 1 and w in y[0][0], f"--finished: {what} {y[0]}")
        y = fin_(); ok(y[0] == [] and quiet(X.check, "--finished", r)[0] == 0, f"regression: --finished accepts a finished run whose outputs lack run/evd/manifest.csv {y}"); o = y[1]
        ok(all(x in o for x in ("record of update 50: yes", "round 1: 4 values, FAD: yes", "the config has the checksum of its first line", "seeds equal to Base: 100 of 100", "M3 are those of the finished table", "levels of the 100 clips are those")), "--finished says what it found")
        one(fin_(base(lambda R: [x.pop("rms") for x in R])), "no column rms", "Base lacks a column"); ok(quiet(X.check, "--finished", r)[0] == 1, "exit code 1"); one(fin_(base(lambda R: R[7].update(m3=.1002))), "Base M3 values", "another M3"); ok(fin_(base(lambda R: R[7].update(m3=.10005)))[0] == [], "M3 within rounding")
        one(fin_(base(lambda R: R[7].update(prompt_id="other"))), "Base prompts", "another prompt"); one(fin_(base(lambda R: R[7].update(clap="x"))), "ValueError", "a column that is no number"); one(fin_(audio=False), "cannot be read", "no Base audio: not a pass"); one(fin_(lambda t: t.state.update({X.BASE: "FAIL"})), "'PASS'", "Base is not PASS")
        REAL_["base"][7, 3] += 2e-4; one(fin_(), "Base levels", "another level"); ok(refuses(lambda: Z.check_base([x | dict(zip(LEV, REAL_["base"][0, :16])) for x in X.base_rows(r)[0]]), "Base levels"), "the analysis stops at the same"); REAL_["base"][7, 3] -= 2e-4
        one(fin_(lambda t: t.y[fin + "resolved_config.yaml"]["train"]["ext"].pop("changed")), "no list train.ext.changed", "no list of changed keys"); one(fin_(lambda t: t.y[fin + "resolved_config.yaml"].update(seed=43)), "gives seed 43", "another seed"); one(fin_(lambda t: t.y.pop(fin + "resolved_config.yaml")), "FileNotFoundError", "no config"); one(fin_(lambda t: t.j[meta(fin, "050")].update(state_sha256=H["B50"])), "give different sha256", "two records of the state at 50")
        for f, word in ((lambda t: t.res[fo]["evd"].update(checkpoint_sha256=H["A50"]), "not the recorded one"), (lambda t: t.res[fo]["evd"].update(round=50), "not 125"), (reg(fo, fin + "evd/per_clip.csv", None), "has no key"), (lambda t: [x.pop("silent") for x in t.t[fin + "evd/per_clip.csv"]], "no column silent")): y = fin_(f); ok(y[0] == [] and "note, P2_RSF_base_s42" in y[1] and word in y[1], f"--finished: the evaluation at 125 that RD1 does not use: {word}: a note")
        Z.load, X.X.levels = load_, lev_; Tree(r)
        # two manifest rows for one clip
        twice = lambda p, **k: lambda t: t.t[p].insert(0, dict(t.t[p][7], **k))
        for f in (e125, e50): stop(twice(f + "manifest.csv", checkpoint_sha256=H["M50"]), "two different rows", "two rows, two states"); stop(twice(f + "manifest.csv", model="ext:x:r050"), "two different rows", "two rows, two models"); ok(go(twice(f + "manifest.csv"))[1] == [], "the same row twice: nothing to decide")
        y = go(twice(f"ext/{X.BASE}/manifest.csv", seed=1))[1]; ok(len(y) == 3 and all("seeds not recorded" in x for x in y), "two seeds for a Base clip: not recorded, a note")
        # the whole extraction, also with repeated items
        names = {it: it + "_r2", "RD50_A": "RD50_A_r3"}; (m := r.parent / "map.txt").write_text("".join(f"{a} = {b}\n" for a, b in names.items()))
        for k, (kw, arg, want) in enumerate((({}, ("-",), {}), (dict(name=it + "_r2", fifty="RD50_A_r3"), ("-", str(m)), names))):
            Tree(r, **kw).write_audio(); out = r.parent / f"out{k}"; o = quiet(X.main, r, out, *arg)[1]; J = json.loads((out / "META.json").read_text()); C = X.X.rd(out / "CLIPS.csv"); ok(len(C) == 400 and {x["arm"] for x in C} == {"base", "A", "M3"} and list(C[0]) == list(X.HEAD) and J["renamed"] == want and list(J["config"]) == [it] and J["m3_round1_finished_run"] == {"42": [1, 2, 3, 4]} and J["package"] == sha(X.HERE / "SHA256SUMS"), f"extraction, names {want}")
            ok([x for x in o.splitlines() if x.startswith("renamed")] == [f"renamed: {a} = {b}" for a, b in want.items()] and {x["item"] for x in X.X.rd(out / "TRAIN.csv")} == {it}, "the mapping is printed, the tables keep the plain names")
        ok(refuses(lambda: quiet(X.main, r, r.parent / "o2"), "STATUS.json"), "a repeated item without a mapping"); ok(refuses(lambda: quiet(X.main, r, r.parent / "o3", it, str(m)), "both skipped and renamed"), "skipped and renamed")
        Tree(r, name=it + "_r2", fifty="RD50_A_r3"); (r / "ext" / it).mkdir(); (r / "ext" / it / "STATUS.json").write_text('{"state": "PASS"}'); ok(refuses(lambda: quiet(X.main, r, r.parent / "o4", "-", str(m)), "itself is PASS"), "the first one is complete: no replacement")
        for k, x in enumerate(("round;raw\n1;2\n", "", [{"round": 1, "raw_rewards": "1,2,3,4"}], None)):
            Tree(r, edit=lambda t: t.t.pop(fin + "training_log.csv") if x is None else t.t.update({fin + "training_log.csv": x})).write_audio(); o = quiet(X.main, r, r.parent / f"log{k}")[1]; J = json.loads((r.parent / f"log{k}/META.json").read_text()); ok(J["m3_round1_finished_run"] == {"42": []} and "round 1 of training_log.csv not available" in o, f"the finished log, case {k}: a note, no crash")
        for k, c in enumerate(X.LOG): ok(refuses(lambda: (Tree(r, edit=lambda t: t.t[run + "rd1_training_clips.csv"][0].pop(c)), quiet(X.main, r, r.parent / f"c{k}")), f"no column {c}"), f"training log without {c}")
        # displacement
        f = r / run / "rd1_displacement.json"; st = r / "ext" / it / "STATUS.json"; good = {"definition": "scale*||BA||_F", "0": 0., "50": 1.5, "125": 2.5}
        def disp(x, rec=True):
            Tree(r)
            if x is not None: f.write_text(x if isinstance(x, str) else json.dumps(x)); j = json.loads(st.read_text()); j["outputs"][f.relative_to(r).as_posix()] = sha(f) if rec else "0" * 64; st.write_text(json.dumps(j))
            return quiet(X.displacement, r, it)
        ok(disp(good) == ({"50": 1.5, "125": 2.5}, ""), "displacement file read"); ok(all((z := disp(*x))[0] is None and "not available" in z[1] for x in ((None,), ("{",), (good | {"125": float("nan")},), (good | {"0": 1.},), (good | {"definition": "other"},), ({"50": 1.},), (good, False))), "displacement missing, torn, not finite, not 0 at the start, another definition, no value, wrong hash: not available, no stop")


def main():
    pics = {k: M.truth(k, *W.M0, W.ARMS, W.beta, W.Dm, W.PC) for k in Q.PICTURES}; want = {"SEL": ("UNRESOLVED", "NOT_AMPLIFIED", "BELOW_PATH", "DARKENS", "BRIGHTENS"), "SHELF": ("RAISED_MORE", "SHELF_AMPLIFIED", "BELOW_PATH", "DARKENS", "BRIGHTENS"), "PATH": ("RAISED_MORE", "NOT_AMPLIFIED", "BETWEEN", "DARKENS", "NO_DRIFT_IN_MARGIN"), "MECH": ("RAISED_MORE", "NOT_AMPLIFIED", "ABOVE_COVARIANCE", "DARKENS", "DARKENS")}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); D = {}
        for k in want:
            D[k] = tables({a: M.cen(x) for a, x in pics[k].items()}, 1. if k == "SEL" else 2.4); save(d / k, *D[k]); out = d / f"{k}.json"
            with contextlib.redirect_stdout(io.StringIO()) as o: Z.main(str(d / k), str(out))
            J = json.loads(out.read_text()); got = tuple(J["labels"][a]["label"] for a in ("GAB", "W", "BC", "A", "B")); ok(got == want[k], f"{k}: labels {got}"); ok(J["pictures_not_spoken_against"] == k, f"{k}: left {J['pictures_not_spoken_against']}")
            ok(not J["deviations"] and len(J["allowed_sentences"]) == (5 if k == "SEL" else 6) and all("{" not in s for s in J["allowed_sentences"]), f"{k}: sentences"); S_ = J["allowed_sentences"]; ok(all(("factor of about 1.11 or more, which the sampling error of these slopes alone violates in about 17 % of cases" if "a quarter of" in s else "factor of about 1.8") in s for s in S_ if "joint drift of arms B and C" in s), "the right condition in every sentence on the joint read-out")
            ok(all("below about 0.8 of that of A" in s for s in S_ if "trained on alone" in s) and all("covariance-predicted drift is orthogonal" in s and "first-order" in s for s in S_ if "for a band reward" in s), "conditions of the gain and the shelf sentence"); ok(len(J["descriptive_sentences"]) == 1 and "95 % interval" in J["descriptive_sentences"][0], "one sentence with numbers for arm C")
            ok(("not too large by a factor of about 1.11" in S_[-1]) == (got[2] == "BELOW_PATH") and ("not too small by a factor of about 1.3" in S_[-1]) == (got[4] == "DARKENS") and ("only if arms A and B make about the same step" in S_[-1]) == (got[0] == "RAISED_MORE"), "the summary carries the conditions of the labels it rests on")
        ok(refuses(lambda: Z.main(str(d / "SEL"), str(d / "SEL.json")), "once"), "second run refused"); ok(refuses(lambda: Z.main(str(d / "SEL"), str(d / "other.json")), "once") and not (d / "other.json").exists(), "second run under another name refused")
        C0, m0, T0 = D["SEL"]; run = lambda C=C0, m=m0, T=T0: Z.analyze(C, m, T); lab = lambda J: {a: v["label"] for a, v in J["labels"].items()}
        def bad_log(f, word, what):
            T = copy.deepcopy(T0); m = copy.deepcopy(m0); f(T, m); ok(refuses(lambda: run(m=m, T=T), word), what)
        bad_log(lambda T, m: m["config"]["RD_C_s43"]["band_reward"]["w"].__setitem__(3, .01), "weights differ", "wrong weight"); bad_log(lambda T, m: m["config"]["RD_B_s43"]["band_reward"].update(alpha=0.), "weights differ", "wrong alpha")
        bad_log(lambda T, m: m["config"]["RD_A_s42"].update(seed=43), "another seed", "wrong seed"); bad_log(lambda T, m: m["run"]["RD_A_s42"]["standardisation"].update(epsilon=.05), "recorded formula", "another epsilon"); bad_log(lambda T, m: m["run"]["RD_A_s42"]["standardisation"].update(ddof=1), "recorded formula", "another ddof"); bad_log(lambda T, m: m["run"].pop("RD_A_s42"), "how it standardised", "formula absent")
        bad_log(lambda T, m: [r.update(round=r["round"] + 1) for r in T if r["item"] == "RD_A_s42"], "rounds 1 to 125", "rounds 2 to 126"); bad_log(lambda T, m: [r.update(clip=r["clip"] + 5) for r in T if r["item"] == "RD_A_s42"], "rounds 1 to 125", "clips 5 to 8"); bad_log(lambda T, m: m["config"].pop("RD_A_s42"), "no config", "config absent")
        bad_log(lambda T, m: T[700].update(reward_used=T[700]["reward_used"] + .001), "logged reward", "altered reward"); bad_log(lambda T, m: T[700].update(reward_used=float("nan")), "logged reward", "nan reward"); bad_log(lambda T, m: T[2900].update(L05=T[2900]["L05"] + 1), "logged reward", "altered level")
        bad_log(lambda T, m: T[900].update(advantage=-T[900]["advantage"]), "advantages", "altered advantage"); bad_log(lambda T, m: T.pop(40), "rounds 1 to 125", "missing row"); bad_log(lambda T, m: T[8].update(prompt_id="other"), "rounds 1 to 125", "two prompts in a round")
        T = copy.deepcopy(T0); T[3]["peak"] = .5; m = copy.deepcopy(m0); m["m3_round1_finished_run"]["44"] = [9, 9, 9, 9]; J = run(m=m, T=T); ok(len(J["deviations"]) == 5 and lab(J) == lab(run()), "peak and round-1 deviations are reported and do not stop")
        def clips(f): C = copy.deepcopy(C0); f(C); return C
        ok(refuses(lambda: run(C=clips(lambda C: C.append(dict(C[5])))), "repeated"), "repeated row"); ok(refuses(lambda: run(C=clips(lambda C: C[5].update(L01=0.))), "Base levels"), "other Base"); ok(refuses(lambda: run(C=clips(lambda C: C[300].update(L07=float("nan")))), "not finite"), "a level that is not finite")
        sel = lambda C, a, s, n: [r for r in C if (r["arm"], r["seed"], r["update"]) == (a, s, n)]; flag = lambda a, s, n, k: lambda C: [r.update(rms=.6) for r in sel(C, a, s, n)[:k]]
        J = run(C=clips(flag("B", 43, 125, 11))); ok(J["labels"]["B"]["update"] == 50 and J["labels"]["B"]["why"].startswith("a run collapsed at update 125") and J["update_125"]["B"]["stopped"] == "COLLAPSED" and any("50 (a run collapsed at 125)" in s for s in J["allowed_sentences"]) and J["pictures_not_spoken_against"] == "NOT_GIVEN", "a collapsed run: update 50 and no statement on the pictures")
        J = run(C=clips(lambda C: (flag("B", 43, 125, 11)(C), flag("B", 42, 50, 11)(C)))); ok(lab(J)["B"] == "UNRESOLVED", "collapse at both updates"); J = run(C=clips(flag("B", 43, 125, 10))); ok(J["labels"]["B"]["update"] == 125, "ten flagged clips are not a collapse")
        J = run(C=clips(lambda C: [r.update(silent="True") or r.update({c: r[c] + 400 * q for c, q in zip(LEV, Q.VC)}) for s in (42, 43, 44) for r in sel(C, "B", s, 125)[:10]])); ok(lab(J)["B"] == "UNRESOLVED", "a label that depends on flagged clips")
        J = run(C=clips(lambda C: sel(C, "C", 43, 125)[7].update(m3=float("nan")))); ok(lab(J)["BC"] == "BELOW_PATH" and lab(J)["B"] == "BRIGHTENS", f"M3 not finite on one clip: {lab(J)}")
        D2 = D["PATH"]; L2 = lab(Z.analyze(*D2)); nan = lambda C, a, n, k, s=(43,): [r.update(m3=float("nan")) for s_ in s for r in sel(C, a, s_, n)[:k]]
        for a in "ABW":
            for n in (125, 50): C = copy.deepcopy(D2[0]); nan(C, a, n, 1); J = Z.analyze(C, *D2[1:]); ok(lab(J) == L2 and all(v["update"] == 125 for v in J["labels"].values()), f"M3 not finite on one clip of {a} at {n}: labels unchanged"); json.dumps(J, allow_nan=False)
            C = copy.deepcopy(D2[0]); nan(C, a, 125, 11); J = Z.analyze(C, *D2[1:]); ok(J["labels"][a]["update"] == 50 and J["update_125"][a]["stopped"] == "COLLAPSED", f"M3 not finite on 11 clips of one run of {a}: collapse"); nan(C, a, 50, 11); ok(lab(Z.analyze(C, *D2[1:]))[a] == "UNRESOLVED", f"the same in {a} at both updates: no label")
        C = copy.deepcopy(D2[0]); nan(C, "B", 125, 100, (42, 43, 44)); nan(C, "B", 50, 100, (42, 43, 44)); J = Z.analyze(C, *D2[1:]); ok(lab(J)["GAB"] == lab(J)["B"] == lab(J)["BC"] == "UNRESOLVED", "no finite M3 at all in arm B: no crash, no label")
        C = copy.deepcopy(D2[0]); w_ = np.array(K["arms"]["A"]["w"])
        for s in (42, 43, 44):
            for r in sel(C, "A", s, 125): r.update({c: r[c] - 1.4 * (w_ / (w_ @ w_))[i] * L2_ for L2_ in [K["pool"]["A"]["sigma"]] for i, c in enumerate(LEV)})
            for r in sel(C, "A", s, 125)[90:]: r.update({c: r[c] + 30 * w_[i] / (w_ @ w_) * K["pool"]["A"]["sigma"] for i, c in enumerate(LEV)}, m3=float("nan"))
        J = Z.analyze(C, *D2[1:]); g_ = J["update_125"]["GAB"]; ok(g_["label_all_clips"] != g_["label_without_flagged"] and lab(J)["GAB"] == "UNRESOLVED" and "flagged" in J["labels"]["GAB"]["why"], f"a gain label that depends on flagged clips: {g_['label_all_clips']} {g_['label_without_flagged']} {J['labels']['GAB']}")
        for k, gone in (("full", ()), ("one missing", ("RD_B_s43",)), ("none", Z.RUNS)):
            C, m, T = copy.deepcopy(D["PATH"]); m["displacement"] = {it: None if it in gone else {"50": 1. + i, "125": 2. + i} for i, it in enumerate(Z.RUNS)}; save(d / f"disp {k}", C, m, T)
            with contextlib.redirect_stdout(io.StringIO()) as o: Z.main(str(d / f"disp {k}"), str(d / f"disp {k}.json"))
            J = json.loads((d / f"disp {k}.json").read_text()); q = Z.analyze(*D["PATH"]); line = next(x for x in o.getvalue().splitlines() if x.startswith("GAB")); B_ = J["labels"]["GAB"]["displacement_B_over_A"]; iB, iA = Z.RUNS.index("RD_B_s43"), Z.RUNS.index("RD_A_s43")
            ok({a: {y: z for y, z in v.items() if y != "displacement_B_over_A"} for a, v in J["labels"].items()} == {a: {y: z for y, z in v.items() if y != "displacement_B_over_A"} for a, v in q["labels"].items()} and J["allowed_sentences"] == q["allowed_sentences"], f"displacement {k}: labels and sentences unchanged")
            ok(("s43 not available" in line) == bool(gone) and "adapter displacement B/A" in line and (B_["s43"] is None if gone else abs(B_["s43"] - (2. + iB) / (2. + iA)) < 1e-12) and all(f"  {a}/A:" in o.getvalue() for a in "BCW"), f"displacement {k}: printed next to the label")
        m = copy.deepcopy(m0); m["skipped"] = ["RD_W_s44"]; J = Z.analyze([r for r in C0 if not (r["arm"] == "W" and r["seed"] == 44 and r["update"] == 125)], m, [r for r in T0 if r["item"] != "RD_W_s44"]); ok(lab(J)["W"] == "UNRESOLVED" and lab(J)["B"] == "BRIGHTENS", "missing run")
        zero = tables({a: np.zeros(16) for a in "ABCW"}, gain=0.); J = Z.analyze(*zero); ok(set(lab(J).values()) == {"UNRESOLVED", "NOT_LEARNED"} and lab(J)["GAB"] == "NOT_LEARNED" and not J["allowed_sentences"], f"runs that learned nothing give no label: {lab(J)}")
        J = Z.analyze(*tables({a: -3 * M.cen(x) for a, x in pics["SEL"].items()})); ok(lab(J)["A"] == "BRIGHTENS" and lab(J)["W"] == "UNRESOLVED" and J["pictures_not_spoken_against"] == "NONE", "reversed drift")
        red = {**pics["SEL"], "W": .3 * .6 * Q.IN + .6 * Q.OUT}; J = Z.analyze(*tables(red)); ok(lab(J)["W"] == "SHELF_REDUCED", "shelf ratio 0.3")
        up = lambda k: run(C=clips(lambda C: [r.update(m3=r["m3"] + k * K["pool"]["B"]["sigma"]) for r in sel(C, "B", 42, 125)])); J = up(5.); ok(max(J["update_125"]["B"]["own_gain_in_pool_sd"]) > 6 and all(v["update"] == 125 for v in J["labels"].values()), "an own gain of 6 to 10 pool sd without flagged clips is not a stop")
        J = up(10.5); ok(J["labels"]["B"]["update"] == 50 and J["labels"]["GAB"]["update"] == 50 and J["labels"]["W"]["update"] == 125 and J["update_125"]["B"]["stopped"] == J["update_125"]["GAB"]["stopped"] == "OUT_OF_RANGE", "an own gain above 10 pool sd: update 50"); ok(not any("collapsed" in s for s in J["allowed_sentences"]) and any("passed the limit at 125" in s for s in J["allowed_sentences"]), "the range rule is not called a collapse")
        J = Z.analyze(*tables({a: M.cen(x) for a, x in pics["PATH"].items()}, gain=0.)); ok(lab(J)["BC"] == "UNRESOLVED" and lab(J)["GAB"] == "NOT_LEARNED" and "SEL" in J["pictures_not_spoken_against"], f"arms B and C learned nothing: no joint drift label, no gain label: {lab(J)}")
        sB = K["pool"]["B"]["sigma"]; sl = {a: M.cen(x) for a, x in pics["SEL"].items()}; gA = sl["A"] @ np.array(K["arms"]["A"]["w"]) / K["pool"]["A"]["sigma"]
        for f, w_ in ((0., "NOT_LEARNED"), (-.2, "NOT_LEARNED"), (1., "UNRESOLVED"), (.5, "RAISED_MORE")): J = Z.analyze(*tables({**sl, "B": f * sl["B"]}, 1., gains={"B": f * gA * sB})); ok(lab(J)["GAB"] == w_, f"SEL, step of B {f}: {lab(J)['GAB']}"); ok(all("below about 0.8" in s for s in J["allowed_sentences"] if "trained on alone" in s), "step condition")
        # the tolerances of the two recomputations, of the peak and of round 1 (each from both sides)
        def nudge(f, k=700): T = copy.deepcopy(T0); r_ = T[k]; f(r_, 1 + abs(r_["m3"]) + sum(abs(r_[c] * w_) for c, w_ in zip(LEV, K["arms"][r_["item"][3]]["w"]))); return T
        ok(refuses(lambda: run(T=nudge(lambda r_, z: r_.update(reward_used=r_["reward_used"] + 3e-6 * z))), "logged reward"), "a reward off by 3e-6 of its size"); ok(lab(run(T=nudge(lambda r_, z: r_.update(reward_used=r_["reward_used"] + 2e-7 * z)))) == lab(run()), "a reward off by 2e-7 of its size")
        o4 = [T0[k]["reward_used"] for k in range(700, 704)]; z4 = max(1 + abs(T0[k]["m3"]) + sum(abs(T0[k][c] * w_) for c, w_ in zip(LEV, K["arms"][T0[k]["item"][3]]["w"])) for k in range(700, 704)); tol = 1e-5 + 4e-6 * z4 / (np.std(o4) + 1e-4)
        ok(refuses(lambda: run(T=nudge(lambda r_, z: r_.update(advantage=r_["advantage"] + 2 * tol))), "advantages"), "an advantage off by twice the tolerance"); ok(lab(run(T=nudge(lambda r_, z: r_.update(advantage=r_["advantage"] + .5 * tol)))) == lab(run()), "an advantage off by half the tolerance")
        adv = np.array([r_["advantage"] for r_ in T0]).reshape(-1, 4); rw = np.array([r_["reward_used"] for r_ in T0]).reshape(-1, 4); ex = (rw - rw.mean(1, keepdims=True)) / (rw.std(1, keepdims=True) + 1e-4); ok((np.abs(adv - ex) > 1e-6 * np.abs(ex)).any() and not run()["deviations"], "single precision misses 1e-6 relative and passes the tolerance of the rules")
        for v, n_ in ((B.PEAK + 2e-4, 1), (B.PEAK - 2e-4, 1), (B.PEAK + 5e-5, 0), (float("nan"), 1)): J = run(T=nudge(lambda r_, z: r_.update(peak=v))); ok(len(J["deviations"]) == n_ and all("1 of 500 training clips did not arrive" in x for x in J["deviations"]), f"peak {v}: {n_} deviations")
        for v, n_ in ((.06, 4), (.04, 0), (float("nan"), 4)): m = copy.deepcopy(m0); m["m3_round1_finished_run"]["43"][0] += v; x = run(m=m)["deviations"]; ok(len(x) == n_ and all("round 1 differs" in y for y in x), f"round 1 off by {v}: {n_} deviations")
        m = copy.deepcopy(m0); m["m3_round1_finished_run"]["43"] = []; x = run(m=m)["deviations"]; ok(len(x) == 4 and all("could not be compared" in y for y in x), "no log of the finished run: said so")
        bad_base = lambda v: clips(lambda C: [r_.update(m3=r_["m3"] + v) for r_ in C if r_["arm"] == "base"]); ok(refuses(lambda: run(C=bad_base(-.6)), "Base M3 values") and refuses(lambda: run(C=bad_base(2e-4)), "Base M3 values") and lab(run(C=bad_base(5e-5))) == lab(run()), "Base M3 that is not that of the finished table")
        # update 50: no small label, and no replacement if update 50 is stopped too
        C = copy.deepcopy(D2[0]); flag("B", 43, 125, 11)(C); J = Z.analyze(C, *D2[1:]); ok(J["update_50_descriptive"]["B"]["label_all_clips"] == "NO_DRIFT_IN_MARGIN" and J["update_50_descriptive"]["B"]["learned"] and lab(J)["B"] == "UNRESOLVED" and "a small drift cannot be claimed at update 50" in J["labels"]["B"]["why"], "no small label at update 50")
        J = run(C=clips(lambda C: (flag("B", 43, 125, 11)(C), flag("B", 42, 50, 11)(C)))); ok(all(J["labels"][a] == J["labels"][a] | {"label": "UNRESOLVED", "update": 125, "why": "a run collapsed at update 125, and update 50 cannot replace it"} for a in ("B", "GAB", "BC")), "stopped at both updates: the reason is given")
        # continued and renamed runs, notes: printed, no label changes; what does not use up the one run
        C, m, T = copy.deepcopy(D["SEL"]); m["run"]["RD_B_s43"]["continued_from"] = [50, 100]; m["notes"] = ["a note of the extractor"]; m["renamed"] = {"RD_A_s42": "RD_A_s42_r2"}; save(d / "cont", C, m, T); mark = d / "cont/RD1_ANALYSIS_DONE.json"; go = lambda o: Z.main(str(d / "cont"), str(o))
        ok(refuses(lambda: go(d / "no such folder/o.json"), "does not exist") and not mark.exists(), "a missing output folder does not use up the run")
        keep_ = (d / "cont/CLIPS.csv").read_bytes(); (d / "cont/CLIPS.csv").write_bytes(keep_.replace(b",rms,", b",rmx,", 1)); ok(refuses(lambda: go(d / "c.json"), "no column rms") and not mark.exists(), "an absent column does not use up the run"); (d / "cont/CLIPS.csv").write_bytes(keep_)
        w_, Z.write = Z.write, lambda p, J: (_ for _ in ()).throw(OSError("disk full"))
        try: go(d / "c.json"); crashed = False
        except OSError: crashed = True
        finally: Z.write = w_
        ok(crashed and not mark.exists() and not list(d.glob("c.json*")), "a crash while the result is written does not use up the run"); o = quiet(go, d / "c.json")[1]; J = json.loads((d / "c.json").read_text()); ok(mark.exists() and not list(d.glob("c.json.tmp")) and J["continued_runs"] == {"RD_B_s43": [50, 100]} and "RD_B_s43: from 50, 100" in o and "a note of the extractor" in o and "RD_A_s42 = RD_A_s42_r2" in o and lab(J) == lab(run()), "continued runs, notes and new names are printed"); ok(refuses(lambda: go(d / "c2.json"), "once"), "then the run is used up")
        bad_log(lambda T, m: (m["run"]["RD_A_s42"].update(continued_from=[50]), T.insert(300, dict(T[300]))), "rounds 1 to 125", "a continued run with a round twice"); bad_log(lambda T, m: T.extend(dict(r_) for r_ in T[200:204]), "rounds 1 to 125", "a round logged again at the end")
        # the four numbers printed with the gain label: true own-gain ratio 1.25, arm B at step f of arm A
        ok([round(W.gain_power(.5, (1.25, f), 3, (1.4,))["1.4"]["label"], 2) for f in (1, .9, .8, .7)] == [.05, .11, .2, .36], "false RAISED_MORE at ratio 1.25")
        config_tests(d / "config")
        tree_tests(d / "tree")
    with tempfile.TemporaryDirectory() as d:
        M.write(Path(d) / "a", M.build()); ok(M.sha(Path(d) / "a") == M.sha(Q.HERE / "rd1_constants.json"), "rd1_constants.json is reproduced byte for byte")
    print(f"PASS {N} checks")


if __name__ == "__main__": main()
